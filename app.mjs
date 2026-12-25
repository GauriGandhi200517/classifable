import {extractFeatures, trainClassifier, predict, validateModel, FEATURE_COUNT} from './engine.mjs';
const $ = id => document.getElementById(id);
const LIMIT=250, CLASS_LIMIT=8, MAX_BYTES=8*1024*1024, IMG_SIZE=80;
const themes=['obsidian','nebula','ocean','ivory','rose','sky'];
let classes=[],model=null,result=null,currentTest=null,training=false,cancelled=false,loading=0,version=0,sequence=0,demo=false,stream=null,cameraTarget=null,cameraToken=0,noticeTimer=0,testRequest=0,importRequest=0;
function uid(){return 'sample-'+(++sequence)}
function el(tag,cls,txt){const e=document.createElement(tag);if(cls)e.className=cls;if(txt!==undefined)e.textContent=txt;return e}
function toast(message){clearTimeout(noticeTimer);$('toast').textContent=message;$('toast').hidden=false;noticeTimer=setTimeout(()=>{$('toast').hidden=true},4800)}
function percent(n){return (100*n).toFixed(1).replace(/\.0$/,'')+'%'}
function samples(){return classes.reduce((n,c)=>n+c.images.length,0)}
function newClass(name){return {id:uid(),label:name,images:[]}}
function clearModel(){model=null;result=null;renderEvaluation();showPrediction()}
function invalidate(message='Dataset changed. Train a new model.'){version++;cancelled=true;clearModel();$('train-state').textContent=message;$('training-progress').value=0;$('progress-number').textContent='0%';$('train-summary').textContent='Model learns only from the training split. The holdout set is not used to fit weights.'}
function resetTest(){currentTest=null;$('test-image').replaceChildren(el('div','image-placeholder'));const p=$('test-image').firstChild;p.append(el('div','target-icon','◎'),el('strong','','Test a new image'),el('span','','Upload an image not used in training.'));showPrediction()}
function resetProject(){cancelled=true;version++;stopCamera();classes=[newClass('Class A'),newClass('Class B')];demo=false;clearModel();resetTest();$('train-state').textContent='Add training examples';$('training-progress').value=0;$('progress-number').textContent='0%';$('train-summary').textContent='Model learns only from the training split. The holdout set is not used to fit weights.';renderClasses();updateStatus()}
function lock(){return training||loading>0}
function updateStatus(){const ready=classes.length>=2&&classes.every(c=>c.images.length>=4)&&!lock();$('class-count').textContent=classes.length;$('sample-count').textContent=samples();$('status-value').textContent=training?'Training':loading?'Loading':model?'Trained':ready?'Ready':'Collect data';$('top-accuracy').textContent=result?percent(result.metrics.validationAccuracy):'—';$('train').disabled=!ready;$('cancel').hidden=!training;$('train').textContent=training?'Training…':'Train model';$('export-model').disabled=!model||training;$('import-model').disabled=lock();$('add-class').disabled=classes.length>=CLASS_LIMIT||lock();$('demo').disabled=lock();$('new-project').disabled=loading>0;$('epochs').disabled=training;$('rate').disabled=training;$('holdout').disabled=training;$('demo-test').hidden=!demo;$('test-file').disabled=loading>0}
function renderClasses(){
  $('class-list').replaceChildren();
  for(const [idx,c] of classes.entries()){
    const card=el('article','class-card');const title=el('div','class-title');
    const name=el('input');name.type='text';name.value=c.label;name.maxLength=64;name.disabled=lock();name.setAttribute('aria-label','Class '+(idx+1)+' name');name.addEventListener('change',()=>{
      const val=name.value.trim();
      if(!val||/[\u0000-\u001f\u007f]/.test(val)||classes.some(other=>other!==c&&other.label.toLowerCase()===val.toLowerCase())){name.value=c.label;toast('Choose a unique, non-empty class label.');return}
      if(val!==c.label){c.label=val;invalidate();renderClasses();updateStatus()}
    });
    const del=el('button','secondary','Remove');del.type='button';del.disabled=classes.length<=2||lock();del.setAttribute('aria-label','Remove '+c.label);del.addEventListener('click',()=>{classes=classes.filter(x=>x.id!==c.id);invalidate();renderClasses();updateStatus()});
    title.append(name,del);card.append(title);
    const meta=el('div','class-meta');meta.append(el('span','',c.images.length+' image'+(c.images.length===1?'':'s')),el('span',c.images.length>=4?'class-good':'',c.images.length>=4?'Ready':'Needs '+(4-c.images.length)+' more'));card.append(meta);
    const strip=el('div','sample-strip');
    for(const [i,s] of c.images.entries()){
      const wrap=el('div','thumb');const photo=el('img');photo.src=s.thumbnail;photo.alt=c.label+' example '+(i+1);const rm=el('button','','×');rm.type='button';rm.disabled=lock();rm.setAttribute('aria-label','Remove '+c.label+' example '+(i+1));rm.addEventListener('click',()=>{c.images=c.images.filter(im=>im.id!==s.id);invalidate();renderClasses();updateStatus()});wrap.append(photo,rm);strip.append(wrap);
    } card.append(strip);
    const controls=el('div','class-controls');const input=el('input','sr-only');input.type='file';input.id='input-'+c.id;input.accept='image/png,image/jpeg,image/webp';input.multiple=true;input.disabled=lock();input.setAttribute('aria-label','Upload images for '+c.label);
    const label=el('label','file-button secondary','+ Images');label.htmlFor=input.id;label.setAttribute('aria-label','Add images to '+c.label);
    input.addEventListener('change',()=>{const files=[...input.files];input.value='';addFiles(c.id,files)});
    const cam=el('button','secondary','Camera');cam.disabled=lock()||samples()>=LIMIT;cam.setAttribute('aria-label','Capture example for '+c.label);cam.addEventListener('click',()=>openCamera(c.id));
    controls.append(label,input,cam);card.append(controls);$('class-list').append(card)
  }
}
function makeCanvas(w,h){const canvas=document.createElement('canvas');canvas.width=w;canvas.height=h;return canvas}
function imageToSample(drawable,w,h){
  if(!w||!h||w*h>16_777_216)throw Error('Decoded image is too large (16 megapixel limit).');
  const canvas=makeCanvas(IMG_SIZE,IMG_SIZE),ctx=canvas.getContext('2d',{willReadFrequently:true});if(!ctx)throw Error('Browser Canvas is unavailable.');
  ctx.fillStyle='#808080';ctx.fillRect(0,0,IMG_SIZE,IMG_SIZE);
  const scale=Math.min(IMG_SIZE/w,IMG_SIZE/h),dw=w*scale,dh=h*scale;ctx.drawImage(drawable,(IMG_SIZE-dw)/2,(IMG_SIZE-dh)/2,dw,dh);
  const pix=ctx.getImageData(0,0,IMG_SIZE,IMG_SIZE).data;const features=extractFeatures(pix,IMG_SIZE,IMG_SIZE);const key=features.map(n=>Math.round(n*1e6)).join(',');
  return {id:uid(),features,key,thumbnail:canvas.toDataURL('image/jpeg',.85)};
}
async function readImage(file){
  if(!file||!file.size||file.size>MAX_BYTES)throw Error('Image must be under 8 MB.');
  const h=new Uint8Array(await file.slice(0,12).arrayBuffer());
  const png=h.length>=8&&h[0]===137&&h[1]===80&&h[2]===78&&h[3]===71&&h[4]===13&&h[5]===10&&h[6]===26&&h[7]===10;
  const jpeg=h[0]===255&&h[1]===216&&h[2]===255;const webp=h[0]===82&&h[1]===73&&h[2]===70&&h[3]===70&&h[8]===87&&h[9]===69&&h[10]===66&&h[11]===80;
  if(!png&&!jpeg&&!webp)throw Error('Choose a valid JPEG, PNG or WebP image.');
  if(typeof createImageBitmap==='function'){const bmp=await createImageBitmap(file);try{return imageToSample(bmp,bmp.width,bmp.height)}finally{bmp.close()}}
  const url=URL.createObjectURL(file);try{const im=new Image();await new Promise((resolve,reject)=>{im.onload=resolve;im.onerror=()=>reject(Error('Image could not be decoded.'));im.src=url});return imageToSample(im,im.naturalWidth,im.naturalHeight)}finally{URL.revokeObjectURL(url)}
}
function isDuplicate(s){return classes.some(c=>c.images.some(im=>im.key===s.key))}
async function addFiles(id,files){
  if(lock()||!files.length)return;
  const c=classes.find(x=>x.id===id);if(!c)return;
  loading++;updateStatus();renderClasses();let added=0,duplicate=0,failed=0,error='';const before=version;
  try{for(const f of files){if(samples()>=LIMIT){error='Image limit reached.';failed++;break}try{const s=await readImage(f);if(version!==before||!classes.includes(c))break;if(isDuplicate(s))duplicate++;else{c.images.push(s);added++}}catch(e){failed++;error=e.message}}}
  finally{loading--;if(added){demo=false;invalidate()}renderClasses();updateStatus();toast([added+' added',duplicate?duplicate+' duplicate'+(duplicate===1?'':'s')+' skipped':'',failed?failed+' skipped: '+error:''].filter(Boolean).join(' · '))}
}
function generateDemoImage(kind,seed){
  const canvas=makeCanvas(IMG_SIZE,IMG_SIZE),ctx=canvas.getContext('2d');
  let s=seed>>>0;const rand=()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return s/4294967296};
  const palettes=[['#a86a44','#ffb26d','#ffd698'],['#2b8269','#63cab2','#a6f3c9'],['#6555a0','#b19ae1','#e1caff']];
  ctx.fillStyle=['#e5e7ea','#dce1df','#ecebe8'][Math.floor(rand()*3)];ctx.fillRect(0,0,IMG_SIZE,IMG_SIZE);
  for(let j=0;j<18;j++){ctx.fillStyle=rand()>.5?'#ffffff25':'#37475412';ctx.fillRect(rand()*80,rand()*80,rand()*15+1,rand()*15+1)}
  const size=22+rand()*8,x=40+(rand()-.5)*12,y=40+(rand()-.5)*12;ctx.fillStyle=palettes[kind][Math.floor(rand()*3)];ctx.strokeStyle=palettes[kind][0];ctx.lineWidth=2;
  ctx.beginPath();if(kind===0){ctx.arc(x,y,size,0,Math.PI*2)}else if(kind===1){ctx.rect(x-size,y-size,size*2,size*2)}else{ctx.moveTo(x,y-size);ctx.lineTo(x-size,y+size);ctx.lineTo(x+size,y+size);ctx.closePath()}ctx.fill();ctx.stroke();
  return imageToSample(canvas,IMG_SIZE,IMG_SIZE);
}
function loadDemo(){if(lock())return;resetProject();classes=['Amber circles','Mint squares','Violet triangles'].map((label,k)=>{const c=newClass(label);for(let i=0;i<10;i++)c.images.push(generateDemoImage(k,1100*(k+1)+i*97));return c});demo=true;invalidate('Demo ready. Train the model.');renderClasses();updateStatus();toast('Loaded 30 original synthetic examples. Try training.')}
async function train(){
  if(lock()||classes.some(c=>c.images.length<4))return;
  const examples=classes.flatMap(c=>c.images.map(s=>({label:c.label,features:s.features,id:s.id})));
  const token=++version;cancelled=false;training=true;clearModel();renderClasses();updateStatus();
  $('train-state').textContent='Preparing stratified split…';$('training-progress').value=0;$('progress-number').textContent='0%';
  try{const trained=await trainClassifier(examples,{epochs:Number($('epochs').value),learningRate:Number($('rate').value),holdout:Number($('holdout').value),seed:42,onProgress(row){if(token!==version)return;const progress=Math.round(row.progress*100);$('training-progress').value=progress;$('progress-number').textContent=progress+'%';$('train-state').textContent='Epoch '+row.epoch+'/'+row.epochs+' · loss '+row.trainLoss.toFixed(4)},shouldCancel:()=>cancelled||token!==version});
    if(token!==version||cancelled)return;model=trained.model;result=trained;$('training-progress').value=100;$('progress-number').textContent='100%';$('train-state').textContent='Training complete';$('train-summary').textContent='Real training completed. '+trained.metrics.trainCount+' training images, '+trained.metrics.validationCount+' held out. Try an unseen image.';renderEvaluation();showPrediction();toast('Model trained. Holdout accuracy: '+percent(trained.metrics.validationAccuracy)+'.');
  }catch(e){if(token===version){$('train-state').textContent=e.name==='AbortError'?'Training cancelled':'Training failed';$('train-summary').textContent=e.message;$('training-progress').value=0;$('progress-number').textContent='0%';toast(e.name==='AbortError'?'Training cancelled.':e.message)}}
  finally{training=false;renderClasses();updateStatus()}
}
function drawChart(history){
  $('loss-chart').replaceChildren();if(!history?.length){$('loss-chart').textContent='No training run yet.';return}
  const ns='http://www.w3.org/2000/svg';const svg=document.createElementNS(ns,'svg');svg.setAttribute('viewBox','0 0 420 176');svg.setAttribute('role','img');svg.setAttribute('aria-label','Training and holdout cross-entropy loss over '+history.length+' epochs');
  const max=Math.max(.0001,...history.flatMap(x=>[x.trainLoss,x.validationLoss]))*1.06;const pad={left:43,right:15,top:16,bottom:30},w=420-pad.left-pad.right,h=176-pad.top-pad.bottom;
  function sv(tag,attrs,text){const e=document.createElementNS(ns,tag);Object.entries(attrs).forEach(([k,v])=>e.setAttribute(k,v));if(text!==undefined)e.textContent=text;return e}
  for(let i=0;i<=4;i++){const y=pad.top+h*(i/4);svg.append(sv('line',{x1:pad.left,y1:y,x2:pad.left+w,y2:y,stroke:'var(--line)','stroke-width':'.8'}),sv('text',{x:pad.left-5,y:y+4,'text-anchor':'end',fill:'var(--muted)','font-size':'10'},(max*(1-i/4)).toFixed(2)))}
  svg.append(sv('text',{x:pad.left,y:166,fill:'var(--muted)','font-size':'11'},'Epoch 1'),sv('text',{x:pad.left+w,y:166,'text-anchor':'end',fill:'var(--muted)','font-size':'11'},'Epoch '+history.length));
  for(const [key,color] of [['trainLoss','var(--train)'],['validationLoss','var(--val)']]){const points=history.map((r,i)=>((pad.left+w*i/Math.max(1,history.length-1)).toFixed(2)+','+(pad.top+h*(1-r[key]/max)).toFixed(2))).join(' ');svg.append(sv('polyline',{points,fill:'none',stroke:color,'stroke-width':'2.5','stroke-linejoin':'round','stroke-linecap':'round'}))}
  $('loss-chart').append(svg);
}
function renderEvaluation(){
  const m=result?.metrics;
  $('eval-intro').textContent=m?'Computed from this training run; the holdout images were excluded from weight fitting.':'Train a classifier to compare real training and holdout results.';
  $('metric-train').textContent=m?percent(m.trainAccuracy):'—';$('metric-val').textContent=m?percent(m.validationAccuracy):'—';$('metric-loss').textContent=m?m.validationLoss.toFixed(3):'—';$('metric-size').textContent=m?m.trainCount+' / '+m.validationCount:'—';drawChart(result?.history);
  $('confusion').replaceChildren();if(!m){$('confusion').textContent='No holdout results yet.';return}
  const tab=el('table'),thead=el('thead'),r=el('tr');r.append(el('th','','Actual / predicted'));for(const label of model.labels){const th=el('th','',label);th.scope='col';r.append(th)}thead.append(r);tab.append(thead);const body=el('tbody');
  for(let i=0;i<model.labels.length;i++){const row=el('tr'),th=el('th','',model.labels[i]);th.scope='row';row.append(th);for(let j=0;j<model.labels.length;j++)row.append(el('td',i===j?'correct':'',String(m.confusion[i][j])));body.append(row)}tab.append(body);$('confusion').append(tab);
}
function showPrediction(){
  $('predictions').replaceChildren();if(!model){$('predictions').append(el('p','muted','Train or import a model to see predictions.'));return}
  if(!currentTest){$('predictions').append(el('p','muted','Model ready. Choose a new test image.'));return}
  try{const scores=predict(model,currentTest.features);const warning=isDuplicate(currentTest);if(warning)$('predictions').append(el('p','micro','This image matches an existing training example. It is not an unseen test.'));
    $('predictions').append(el('p','pred-top','Top prediction: '+scores[0].label));
    for(const {label,probability} of scores){const row=el('div','pred-row'),lbl=el('div','pred-label');lbl.append(el('strong','',label),el('span','',percent(probability)));const bar=el('progress');bar.max=1;bar.value=probability;bar.setAttribute('aria-label',label+' model score');row.append(lbl,bar);$('predictions').append(row)}
  }catch(e){$('predictions').append(el('p','muted',e.message))}
}
function showTest(sample){testRequest++;currentTest=sample;const image=el('img');image.src=sample.thumbnail;image.alt='Local test image';$('test-image').replaceChildren(image);showPrediction()}
function downloadModel(){
  if(!model||training)return;const b=new Blob([JSON.stringify(validateModel(model),null,2)],{type:'application/json'});const url=URL.createObjectURL(b);const a=el('a');a.href=url;a.download='ClassiFable-model.json';document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),1000);toast('Model exported: learned weights, labels and preprocessing only.')
}
async function importModel(file){if(lock()||!file)return;const token=++importRequest,atVersion=version;try{if(file.size>512*1024)throw Error('Model JSON exceeds the 512 KB limit.');const candidate=validateModel(JSON.parse(await file.text()));if(token!==importRequest||atVersion!==version||lock())return;version++;model=candidate;result=null;$('train-state').textContent='Imported trained model';$('train-summary').textContent='Model weights imported. Original training metrics are not available.';$('training-progress').value=100;$('progress-number').textContent='Ready';renderEvaluation();showPrediction();updateStatus();toast('Imported model. Ready for a new test image.')}catch(e){if(token===importRequest&&atVersion===version)toast('Import rejected: '+e.message)}}
function stopCamera(){cameraToken++;if(stream){stream.getTracks().forEach(t=>t.stop());stream=null}$('camera-video').srcObject=null;$('capture').disabled=true;cameraTarget=null;if($('camera-dialog').open)$('camera-dialog').close()}
async function openCamera(target){
  if(lock())return;stopCamera();cameraTarget=target;const token=++cameraToken;
  $('camera-status').textContent='Waiting for camera permission…';$('camera-dialog').showModal();
  try{if(!navigator.mediaDevices?.getUserMedia)throw Error('Camera is not supported here. Use an image file.');const local=await navigator.mediaDevices.getUserMedia({video:{facingMode:'environment',width:{ideal:640},height:{ideal:480}},audio:false});
  if(token!==cameraToken||!$('camera-dialog').open){local.getTracks().forEach(t=>t.stop());return}
  stream=local;$('camera-video').srcObject=local;await $('camera-video').play();if(token!==cameraToken)return;$('camera-status').textContent='Camera is active only in this dialog.';$('capture').disabled=false;
  for(const t of stream.getTracks())t.addEventListener('ended',()=>{if(token===cameraToken){stopCamera();toast('Camera stopped. Upload an image instead.')}})
  }catch(e){if(token!==cameraToken)return;stream?.getTracks().forEach(t=>t.stop());stream=null;$('camera-video').srcObject=null;$('camera-status').textContent='Camera unavailable or permission denied. Close and choose an image file.';$('capture').disabled=true}
}
function capture(){
  try{const video=$('camera-video');if(!stream||!video.videoWidth)throw Error('Camera image not ready.');const target=cameraTarget;const sample=imageToSample(video,video.videoWidth,video.videoHeight);stopCamera();if(target==='test'){showTest(sample);return}const c=classes.find(x=>x.id===target);if(!c)return;if(samples()>=LIMIT)throw Error('Image limit reached.');if(isDuplicate(sample))throw Error('Duplicate or indistinguishable image skipped.');c.images.push(sample);demo=false;invalidate();renderClasses();updateStatus();toast('Camera image added.')}catch(e){stopCamera();toast(e.message)}
}
$('theme').addEventListener('change',()=>{const theme=$('theme').value;if(themes.includes(theme)){document.documentElement.dataset.theme=theme;try{localStorage.setItem('classifable-theme',theme)}catch{}}});
try{const t=localStorage.getItem('classifable-theme');if(themes.includes(t)){$('theme').value=t;document.documentElement.dataset.theme=t}}catch{}
$('add-class').addEventListener('click',()=>{if(classes.length>=CLASS_LIMIT||lock())return;let n=classes.length+1;while(classes.some(c=>c.label.toLowerCase()==='class '+n))n++;classes.push(newClass('Class '+n));demo=false;invalidate();renderClasses();updateStatus()});
$('demo').addEventListener('click',loadDemo);
$('new-project').addEventListener('click',()=>{if(!loading){resetProject();toast('Project cleared. Photos and model removed.')}});
$('train').addEventListener('click',train);
$('cancel').addEventListener('click',()=>{cancelled=true;$('train-state').textContent='Cancelling…'});
$('epochs').addEventListener('input',()=>{$('epoch-value').textContent=$('epochs').value});
$('test-file').addEventListener('change',async()=>{const f=$('test-file').files?.[0];$('test-file').value='';if(!f)return;const token=++testRequest,atVersion=version;try{const sample=await readImage(f);if(token===testRequest&&atVersion===version)showTest(sample)}catch(e){if(token===testRequest&&atVersion===version)toast(e.message)}});
$('demo-test').addEventListener('click',()=>{const n=sequence%3;showTest(generateDemoImage(n,9955+sequence*137))});
$('export-model').addEventListener('click',downloadModel);
$('import-model').addEventListener('change',()=>{const f=$('import-model').files?.[0];$('import-model').value='';importModel(f)});
$('camera-test').addEventListener('click',()=>openCamera('test'));$('close-camera').addEventListener('click',stopCamera);$('camera-dialog').addEventListener('cancel',e=>{e.preventDefault();stopCamera()});$('capture').addEventListener('click',capture);
window.addEventListener('pagehide',stopCamera);document.addEventListener('visibilitychange',()=>{if(document.hidden&&$('camera-dialog').open)stopCamera()});
resetProject();
