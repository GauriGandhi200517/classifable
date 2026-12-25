// Browser-local image classifier: fixed handcrafted features + learned softmax weights.
// No runtime dependencies, network requests, pretrained weights, or image persistence.
export const LIMITS = Object.freeze({minClasses:2,maxClasses:12,minPerClass:4,maxSamples:250,maxPixels:16_777_216,maxLabelLength:64});
export const FEATURE_VERSION = "rgba16-spatial-hist-edge-v1";
export const FEATURE_COUNT = 176;
const GRID=16, SCALE_FLOOR=0.05, CLIP=6;
const assert=(condition,message)=>{if(!condition)throw new Error(message)};
const finiteNumber=(n)=>typeof n==="number" && Number.isFinite(n);
const validInt=(n,min,max)=>Number.isInteger(n)&&n>=min&&n<=max;
const numericVector=(a,length,min,max,what)=>{
  assert((Array.isArray(a)||ArrayBuffer.isView(a)) && a.length===length, what+" must have "+length+" values.");
  const cleaned=Array.from(a);
  assert(cleaned.every(v=>finiteNumber(v)&&v>=min&&v<=max),what+" contains out-of-range values.");
  return cleaned;
};
const labelText=(v)=>{
  assert(typeof v==="string" && v===v.trim() && v.length>0 && v.length<=LIMITS.maxLabelLength && !/[\u0000-\u001f\u007f]/.test(v),"Invalid class label.");
  return v;
};
const meanOf=(array)=>array.reduce((a,b)=>a+b,0)/array.length;
const rand=(seed)=>{let s=seed>>>0;return ()=>{s=(s+0x6D2B79F5)>>>0;let t=Math.imul(s^(s>>>15),1|s);t^=t+Math.imul(t^(t>>>7),61|t);return ((t^(t>>>14))>>>0)/4294967296}};
const shuffle=(array,rng)=>{const a=[...array];for(let i=a.length-1;i>0;i--){const j=Math.floor(rng()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a};
const clamp=(x,lo,hi)=>Math.min(hi,Math.max(lo,x));
const offset=(x,y)=>y*GRID+x;

// Input: RGBA bytes of an already decoded image. Sample a normalized 16x16 grid
// (bilinear interpolation), then summarize spatial RGB, gray texture, histograms,
// block edge strengths, and gradient direction. Alpha is composited on neutral gray.
// No resizing or normalization is learned from holdout.
export function extractFeatures(rgba,width,height){
  assert(validInt(width,1,LIMITS.maxPixels)&&validInt(height,1,LIMITS.maxPixels)&&width*height<=LIMITS.maxPixels,"Image dimensions exceed the supported pixel cap.");
  assert((Array.isArray(rgba)||ArrayBuffer.isView(rgba)) && rgba.length===width*height*4,"RGBA data length does not match the image dimensions.");
  const channels=[new Float64Array(GRID*GRID),new Float64Array(GRID*GRID),new Float64Array(GRID*GRID)];
  const gray=new Float64Array(GRID*GRID);
  const get=(px,py,c)=>{
    const i=(py*width+px)*4;
    const a=rgba[i+3]/255, value=rgba[i+c]/255;
    assert(finiteNumber(a)&&finiteNumber(value)&&a>=0&&a<=1&&value>=0&&value<=1,"Invalid RGBA pixel.");
    return a*value+(1-a)*0.5;
  };
  for(let y=0;y<GRID;y++)for(let x=0;x<GRID;x++){
    const sx=clamp((x+0.5)*width/GRID-0.5,0,width-1),sy=clamp((y+0.5)*height/GRID-0.5,0,height-1);
    const x0=Math.floor(sx),y0=Math.floor(sy),x1=Math.min(x0+1,width-1),y1=Math.min(y0+1,height-1),dx=sx-x0,dy=sy-y0;
    const i=offset(x,y);
    for(let c=0;c<3;c++)channels[c][i]=(get(x0,y0,c)*(1-dx)+get(x1,y0,c)*dx)*(1-dy)+(get(x0,y1,c)*(1-dx)+get(x1,y1,c)*dx)*dy;
    gray[i]=channels[0][i]*0.299+channels[1][i]*0.587+channels[2][i]*0.114;
  }
  const out=[];
  const pool=(a,blocks)=>{
    const step=GRID/blocks;
    for(let by=0;by<blocks;by++)for(let bx=0;bx<blocks;bx++){
      let sum=0;for(let y=by*step;y<(by+1)*step;y++)for(let x=bx*step;x<(bx+1)*step;x++)sum+=a[offset(x,y)];
      out.push(sum/(step*step));
    }
  };
  for(const c of channels)pool(c,4); // 48 spatial RGB features
  pool(gray,8);                      // 64 grayscale texture features
  for(const c of channels){          // 24 normalized 8-bin channel histograms
    const hist=Array(8).fill(0);for(const v of c)hist[Math.min(7,Math.floor(v*8))]++;
    out.push(...hist.map(n=>n/c.length));
  }
  const dxs=new Float64Array(GRID*GRID),dys=new Float64Array(GRID*GRID),angles=Array(8).fill(0);
  let magnitudeSum=0;
  for(let y=0;y<GRID;y++)for(let x=0;x<GRID;x++){
    const i=offset(x,y),dx=gray[offset(Math.min(x+1,GRID-1),y)]-gray[offset(Math.max(0,x-1),y)],dy=gray[offset(x,Math.min(y+1,GRID-1))]-gray[offset(x,Math.max(0,y-1))];
    dxs[i]=Math.abs(dx);dys[i]=Math.abs(dy);
    const mag=Math.hypot(dx,dy);
    if(mag>1e-8){const bin=Math.min(7,Math.floor((Math.atan2(dy,dx)+Math.PI)/(2*Math.PI)*8));angles[bin]+=mag;magnitudeSum+=mag}
  }
  pool(dxs,4);pool(dys,4);             // 32 spatial absolute-gradient features
  out.push(...angles.map(n=>magnitudeSum?n/magnitudeSum:0)); // 8 orientation features
  assert(out.length===FEATURE_COUNT,"Internal feature shape mismatch.");
  return out;
}

const validatedExamples=(examples)=>{
  assert(Array.isArray(examples)&&examples.length<=LIMITS.maxSamples,"Use at most "+LIMITS.maxSamples+" images.");
  const ids=new Set(),fingerprints=new Set(),groups=new Map();
  for(let i=0;i<examples.length;i++){
    const row=examples[i];assert(row&&typeof row==="object","Invalid example.");
    const label=labelText(row.label),features=numericVector(row.features,FEATURE_COUNT,-1,1,"Example features");
    const id=row.id??i;
    assert((typeof id==="string"&&id.length<=256&&id.length>0)||(typeof id==="number"&&Number.isSafeInteger(id)),"Invalid example ID.");
    assert(!ids.has(id),"Duplicate example ID. Each image needs a distinct sample ID.");ids.add(id);
    // Quantize to six decimals for near-identical fixed feature vectors. This
    // prevents exact/indistinguishable features crossing train/holdout, not all perceptual duplicates.
    const key=features.map(x=>Math.round(x*1e6)).join(",");
    assert(!fingerprints.has(key),"Duplicate or indistinguishable image features. Use distinct, varied images before training.");
    fingerprints.add(key);
    if(!groups.has(label))groups.set(label,[]);
    groups.get(label).push({label,features,id});
  }
  assert(groups.size>=LIMITS.minClasses&&groups.size<=LIMITS.maxClasses,"Use "+LIMITS.minClasses+"–"+LIMITS.maxClasses+" classes.");
  for(const [label,rows] of groups)assert(rows.length>=LIMITS.minPerClass,'Class "'+label+'" needs at least '+LIMITS.minPerClass+' distinct images.');
  return groups;
};
const splitExamples=(groups,holdout,seed)=>{
  const rng=rand(seed),train=[],validation=[];
  for(const rows of groups.values()){
    const mixed=shuffle(rows,rng);
    const n=clamp(Math.round(mixed.length*holdout),1,mixed.length-1);
    validation.push(...mixed.slice(0,n));train.push(...mixed.slice(n));
  }
  return {train:shuffle(train,rng),validation:shuffle(validation,rng)};
};
const fitStandardization=(train)=>{
  const mean=Array(FEATURE_COUNT).fill(0),scale=Array(FEATURE_COUNT).fill(0);
  for(const {features} of train)for(let j=0;j<FEATURE_COUNT;j++)mean[j]+=features[j]/train.length;
  for(const {features} of train)for(let j=0;j<FEATURE_COUNT;j++)scale[j]+=(features[j]-mean[j])**2/train.length;
  for(let j=0;j<FEATURE_COUNT;j++)scale[j]=Math.max(SCALE_FLOOR,Math.sqrt(scale[j]));
  return {mean,scale};
};
const normalize=(features,mean,scale)=>features.map((v,j)=>clamp((v-mean[j])/scale[j],-CLIP,CLIP));
const probabilities=(weights,bias,x)=>{
  const logits=weights.map((row,c)=>{let s=bias[c];for(let j=0;j<x.length;j++)s+=row[j]*x[j];return s});
  const max=Math.max(...logits),exp=logits.map(z=>Math.exp(z-max)),sum=exp.reduce((a,b)=>a+b,0);return exp.map(z=>z/sum);
};
const argmax=(arr)=>arr.reduce((max,v,i)=>v>arr[max]?i:max,0);
const evaluate=(rows,weights,bias,classCount)=>{
  let loss=0,correct=0;
  const confusion=Array.from({length:classCount},()=>Array(classCount).fill(0));
  for(const {x,y} of rows){
    const p=probabilities(weights,bias,x),actual=argmax(p);
    loss-=Math.log(Math.max(p[y],1e-15));
    if(actual===y)correct++;
    confusion[y][actual]++;
  }
  return {loss:loss/rows.length,accuracy:correct/rows.length,confusion};
};
const cancellationError=()=>{const e=new Error("Training cancelled.");e.name="AbortError";return e};
const yieldTask=()=>new Promise(resolve=>setTimeout(resolve,0));

export async function trainClassifier(examples,options={}){
  assert(options&&typeof options==="object","Invalid training options.");
  const {epochs=80,learningRate=0.15,seed=42,holdout=0.2,onProgress,shouldCancel}=options;
  assert(validInt(epochs,1,300),"Epochs must be 1–300.");
  assert(finiteNumber(learningRate)&&learningRate>=0.001&&learningRate<=1,"Learning rate must be 0.001–1.");
  assert(validInt(seed,0,4294967295),"Seed must be an unsigned 32-bit integer.");
  assert(finiteNumber(holdout)&&holdout>=0.1&&holdout<=0.5,"Holdout fraction must be 0.1–0.5.");
  assert(onProgress===undefined||typeof onProgress==="function","Invalid progress callback.");
  assert(shouldCancel===undefined||typeof shouldCancel==="function","Invalid cancellation callback.");
  const canceled=()=>Boolean(shouldCancel?.());
  if(canceled())throw cancellationError();
  const groups=validatedExamples(examples),labels=[...groups.keys()],K=labels.length,D=FEATURE_COUNT;
  const {train,validation}=splitExamples(groups,holdout,seed);
  const {mean,scale}=fitStandardization(train); // only training samples
  const prepared=(rows)=>rows.map(row=>({x:normalize(row.features,mean,scale),y:labels.indexOf(row.label)}));
  const trainRows=prepared(train),valRows=prepared(validation);
  const weights=Array.from({length:K},()=>Array(D).fill(0)),bias=Array(K).fill(0),history=[];
  const reg=0.001;
  for(let epoch=1;epoch<=epochs;epoch++){
    if(canceled())throw cancellationError();
    // Full-batch cross-entropy : dL/dz = p - onehot(y).
    // Regularization is only on weights. Weight updates observe training rows only.
    const gw=Array.from({length:K},()=>new Float64Array(D)),gb=new Float64Array(K);
    for(const {x,y} of trainRows){
      const p=probabilities(weights,bias,x);
      for(let c=0;c<K;c++){
        const err=p[c]-(c===y?1:0);gb[c]+=err;
        for(let j=0;j<D;j++)gw[c][j]+=err*x[j];
      }
    }
    // Gentle decay for bounded full-batch optimization; no selection based on holdout.
    const lr=learningRate/Math.sqrt(1+(epoch-1)*0.025);
    for(let c=0;c<K;c++){
      bias[c]-=lr*gb[c]/trainRows.length;
      for(let j=0;j<D;j++)weights[c][j]-=lr*(gw[c][j]/trainRows.length+reg*weights[c][j]);
    }
    const tr=evaluate(trainRows,weights,bias,K),va=evaluate(valRows,weights,bias,K);
    const item={epoch,trainLoss:tr.loss,validationLoss:va.loss,trainAccuracy:tr.accuracy,validationAccuracy:va.accuracy};
    history.push(item);
    onProgress?.({...item,epochs,totalEpochs:epochs,progress:epoch/epochs});
    // Yield to the browser to repaint and allow cancellation even without a worker.
    await yieldTask();
  }
  if(canceled())throw cancellationError();
  const tr=evaluate(trainRows,weights,bias,K),va=evaluate(valRows,weights,bias,K);
  const model=validateModel({type:"classifable-softmax",version:1,featureVersion:FEATURE_VERSION,featureCount:D,labels,mean,scale,weights,bias});
  const perClass=labels.map((label,i)=>{
    const support=va.confusion[i].reduce((a,b)=>a+b,0),predicted=va.confusion.reduce((s,r)=>s+r[i],0),tp=va.confusion[i][i];
    const precision=predicted?tp/predicted:0,recall=support?tp/support:0;
    return {label,support,predicted,precision,recall,f1:(precision+recall)?2*precision*recall/(precision+recall):0};
  });
  const metrics={trainAccuracy:tr.accuracy,validationAccuracy:va.accuracy,trainCount:train.length,validationCount:validation.length,confusion:va.confusion,validationLoss:va.loss,trainLoss:tr.loss,perClass,macroF1:meanOf(perClass.map(c=>c.f1)),classCounts:labels.map(label=>({label,train:train.filter(r=>r.label===label).length,validation:validation.filter(r=>r.label===label).length}))};
  return {model,metrics,history,split:{train:train.map(r=>r.id),validation:validation.map(r=>r.id)}};
}

// Strictly clone only the known JSON model shape. Unknown fields are discarded.
// No executable code, URLs, serialized functions, or training photos are accepted.
export function validateModel(obj){
  assert(obj&&typeof obj==="object"&&!Array.isArray(obj),"Invalid classifier model.");
  assert(obj.type==="classifable-softmax"&&obj.version===1&&obj.featureVersion===FEATURE_VERSION&&obj.featureCount===FEATURE_COUNT,"Unsupported classifier model format or features.");
  assert(Array.isArray(obj.labels)&&validInt(obj.labels.length,LIMITS.minClasses,LIMITS.maxClasses),"Invalid model class count.");
  const labels=obj.labels.map(labelText);assert(new Set(labels).size===labels.length,"Duplicate model labels.");
  const K=labels.length,D=FEATURE_COUNT;
  const mean=numericVector(obj.mean,D,-1,1,"Model means"),scale=numericVector(obj.scale,D,SCALE_FLOOR,2,"Model scales");
  assert(Array.isArray(obj.weights)&&obj.weights.length===K,"Invalid weight shape.");
  const weights=obj.weights.map((w)=>numericVector(w,D,-1e4,1e4,"Model weights"));
  const bias=numericVector(obj.bias,K,-1e4,1e4,"Model biases");
  return {type:"classifable-softmax",version:1,featureVersion:FEATURE_VERSION,featureCount:D,labels,mean,scale,weights,bias};
}

export function predict(model,features){
  const checked=validateModel(model),f=numericVector(features,FEATURE_COUNT,-1,1,"Prediction features");
  const p=probabilities(checked.weights,checked.bias,normalize(f,checked.mean,checked.scale));
  return checked.labels.map((label,i)=>({label,probability:p[i]})).sort((a,b)=>b.probability-a.probability);
}
