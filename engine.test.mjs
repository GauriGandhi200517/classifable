import test from "node:test";
import assert from "node:assert/strict";
import {extractFeatures,trainClassifier,predict,validateModel,FEATURE_COUNT,FEATURE_VERSION,LIMITS} from "./engine.mjs";
function sample(kind,variant=0,width=32,height=32){
  const pixels=new Uint8ClampedArray(width*height*4);
  const shift=variant%5-2, shade=30+variant*3, accent=210-variant;
  for(let y=0;y<height;y++)for(let x=0;x<width;x++){
    let inside=kind==="vertical"?Math.abs(x-width/2-shift)<width/6:kind==="horizontal"?Math.abs(y-height/2-shift)<height/6:Math.abs((x-y)-shift)<width/6;
    const i=(y*width+x)*4, v=inside?accent:shade;
    pixels[i]=v;pixels[i+1]=v;pixels[i+2]=v;pixels[i+3]=255;
  }
  return extractFeatures(pixels,width,height);
}
const labels=["vertical","horizontal","diagonal"];
function dataset(n=8){return labels.flatMap(label=>Array.from({length:n},(_,i)=>({label,id:label+"-"+i,features:sample(label,i)})))}
const opts={epochs:45,seed:17,learningRate:0.15,holdout:0.25};
test("fixed dimension and finite features, independent of input dimensions",()=>{
  const one=extractFeatures(new Uint8Array([255,0,0,255]),1,1);
  assert.equal(one.length,FEATURE_COUNT);
  assert.ok(one.every(n=>Number.isFinite(n)&&n>=0&&n<=1));
  assert.equal(FEATURE_VERSION,"rgba16-spatial-hist-edge-v1");
  const pixels=new Uint8Array(8*8*4);for(let i=0;i<pixels.length;i+=4)pixels.set([255,0,0,255],i);
  assert.deepEqual(one,extractFeatures(pixels,8,8));
  assert.notDeepEqual(sample("vertical"),sample("horizontal"));
});
test("bad image inputs rejected",()=>{
  assert.throws(()=>extractFeatures(new Uint8Array(4),0,1),/dimensions/);
  assert.throws(()=>extractFeatures(new Uint8Array(3),1,1),/length/);
  assert.throws(()=>extractFeatures([0,0,NaN,255],1,1),/Invalid RGBA/);
  assert.throws(()=>extractFeatures([0,0,0,255],LIMITS.maxPixels,2),/dimensions/);
});
test("real gradient training learns multiclass spatial patterns and measured history",async()=>{
  const progress=[];
  const r=await trainClassifier(dataset(),{...opts,onProgress:row=>progress.push(row)});
  assert.equal(r.history.length,opts.epochs);
  assert.equal(progress.length,opts.epochs);
  assert.equal(progress.at(-1).progress,1);
  assert.ok(r.history.at(-1).trainLoss<r.history[0].trainLoss);
  assert.ok(r.metrics.trainAccuracy>=0.9);
  assert.ok(r.metrics.validationAccuracy>=0.9);
  assert.equal(r.metrics.confusion.flat().reduce((a,b)=>a+b,0),r.metrics.validationCount);
  assert.equal(r.metrics.trainCount+r.metrics.validationCount,24);
  assert.ok(r.model.weights.flat().some(x=>Math.abs(x)>1e-4));
  assert.equal(r.metrics.perClass.length,3);
  for(const label of labels){
    const p=predict(r.model,sample(label,9));
    assert.equal(p[0].label,label);
    assert.ok(Math.abs(p.reduce((s,v)=>s+v.probability,0)-1)<1e-12);
    assert.ok(p.every(v=>v.probability>=0&&v.probability<=1));
  }
});
test("seeded holdout disjoint and standardization training-only",async()=>{
  const data=dataset();
  const a=await trainClassifier(data,{...opts,epochs:3});
  const b=await trainClassifier(data,{...opts,epochs:3});
  assert.deepEqual(a,b);
  const trainIDs=new Set(a.split.train),validationIDs=new Set(a.split.validation);
  assert.equal(trainIDs.size+validationIDs.size,data.length);
  assert.ok(a.split.validation.every(id=>!trainIDs.has(id)));
  for(const c of a.metrics.classCounts){assert.equal(c.train,6);assert.equal(c.validation,2)}
  const trainData=data.filter(d=>trainIDs.has(d.id));
  const expected=trainData.reduce((s,d)=>s+d.features[0],0)/trainData.length;
  assert.ok(Math.abs(a.model.mean[0]-expected)<1e-12);
});
test("model JSON roundtrip, unknown fields removed, malformed models rejected",async()=>{
  const {model}=await trainClassifier(dataset(),{...opts,epochs:4});
  const restored=validateModel(JSON.parse(JSON.stringify({...model,arbitrary:"ignored"})));
  assert.equal("arbitrary" in restored,false);
  assert.deepEqual(restored,model);
  assert.deepEqual(predict(restored,sample("horizontal",9)),predict(model,sample("horizontal",9)));
  assert.throws(()=>validateModel({...model,featureVersion:"other"}),/Unsupported/);
  assert.throws(()=>validateModel({...model,labels:["x","x","z"]}),/Duplicate/);
  assert.throws(()=>validateModel({...model,scale:model.scale.map(()=>0)}),/out-of-range/);
  assert.throws(()=>validateModel({...model,weights:model.weights.slice(1)}),/shape/);
  const weights=model.weights.map(row=>[...row]);weights[0][0]=Infinity;
  assert.throws(()=>validateModel({...model,weights}),/out-of-range/);
  assert.throws(()=>predict(model,[0]),/values/);
});
test("bad data, duplicate IDs and indistinguishable features rejected before split",async()=>{
  await assert.rejects(trainClassifier(dataset(3),opts),/at least 4/);
  await assert.rejects(trainClassifier(dataset().filter(d=>d.label===labels[0]),opts),/classes/);
  let d=dataset();d[1].id=d[0].id;await assert.rejects(trainClassifier(d,opts),/Duplicate example ID/);
  d=dataset();d[1].features=d[0].features;await assert.rejects(trainClassifier(d,opts),/Duplicate or indistinguishable/);
  d=dataset();d[0].features=[0];await assert.rejects(trainClassifier(d,opts),/values/);
  d=dataset();d[0].label=" ";await assert.rejects(trainClassifier(d,opts),/Invalid class label/);
  await assert.rejects(trainClassifier(dataset(),{...opts,holdout:0}),/Holdout/);
  await assert.rejects(trainClassifier(dataset(),{...opts,epochs:301}),/Epochs/);
});
test("cancellation throws AbortError, not a partial model",async()=>{
  let stop=false,calls=0;
  await assert.rejects(trainClassifier(dataset(),{...opts,onProgress:()=>{calls++;stop=true},shouldCancel:()=>stop}),{name:"AbortError"});
  assert.equal(calls,1);
});
