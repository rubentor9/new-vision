// app.js — Visão Noturna IA TURBO (auto) — 2025-08-11
// Requer: opencv.js 4.7+, tfjs 4.16+, coco-ssd 2.2.2
// Funciona em iPhone (Safari) via HTTPS/localhost.


// ===== Referências DOM =====
const video = document.getElementById('video');
const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d', { willReadFrequently:true });
const startBtn = document.getElementById('startBtn');
const gate = document.getElementById('gate');
const ui = document.getElementById('ui');
const modeSel = document.getElementById('mode');
const fpsOut = document.getElementById('fps');
const confOut = document.getElementById('conf');

const br = document.getElementById('br');
const gm = document.getElementById('gm');
const ct = document.getElementById('ct');
const dn = document.getElementById('dn');

const cLo = document.getElementById('cLo');
const cHi = document.getElementById('cHi');
const aMin = document.getElementById('aMin');
const arMin = document.getElementById('arMin');
const arMax = document.getElementById('arMax');

const autoChk = document.getElementById('auto');
const stabChk = document.getElementById('stab');
const antiflChk = document.getElementById('antifl');


// ===== Estado =====
let cvReady=false, started=false;
let fpsAvg=0, lastTS=performance.now();
let sceneDark=0, sceneDarkEma=0;
let emaFrame=null, prevGrayOpt=null, stabOffset={x:0,y:0};
let confScore=0, lastModeAuto='screenPro';

// IA
let cocoModel=null, aiBusy=false, tfReady=false;
const aiCanvBoost = document.createElement('canvas');
const aiCtxBoost  = aiCanvBoost.getContext('2d', { willReadFrequently:true });
const aiCanvBal   = document.createElement('canvas');
const aiCtxBal    = aiCanvBal.getContext('2d',   { willReadFrequently:true });
const roiCanvas   = document.createElement('canvas');
const roiCtx      = roiCanvas.getContext('2d',   { willReadFrequently:true });

// Tracking simples (suavização das caixas)
let lastBoxes=[]; // [{x,y,w,h,class,score,id}]
let nextId=1;


// ===== Helpers =====
function updateFPS(){
  const now=performance.now(); const inst=1000/(now-lastTS);
  fpsAvg = fpsAvg ? fpsAvg*0.9 + inst*0.1 : inst;
  lastTS = now; fpsOut.textContent = fpsAvg.toFixed(1);
}

async function initCamera(){
  const stream = await navigator.mediaDevices.getUserMedia({
    video:{
      facingMode:'environment',
      width:{ideal:1920}, height:{ideal:1080},
      frameRate:{ideal:60, min:30}
    },
    audio:false
  });
  video.srcObject = stream; await video.play();
  canvas.width = video.videoWidth || 1280;
  canvas.height = video.videoHeight || 720;
  aiCanvBoost.width = aiCanvBal.width = roiCanvas.width = canvas.width;
  aiCanvBoost.height = aiCanvBal.height = roiCanvas.height = canvas.height;
}

function clamp01(v){ return Math.min(1, Math.max(0,v)); }

// Histograma avançado ↔︎ indicador de escuridão (0..1) com histerese
function analyzeBrightnessAdvanced(imgData){
  const step=12, d=imgData.data; let sumY=0,n=0; let darkCount=0;
  for(let i=0;i<d.length;i+=step*4){
    const r=d[i], g=d[i+1], b=d[i+2];
    // Luma aproximada sRGB
    const y=(0.2627*r + 0.6780*g + 0.0593*b)/255;
    sumY+=y; n++;
    if(y<0.22) darkCount++;
  }
  const mean = sumY/Math.max(1,n);
  const fracDark = darkCount/Math.max(1,n);
  // Índice de escuridão ponderado pela fração de pixeis escuros
  const idx = clamp01( (0.55 - mean)*1.2 * 0.7 + fracDark*0.6 );
  // EMA com histerese leve para evitar flicker
  sceneDarkEma = sceneDarkEma ? sceneDarkEma*0.85 + idx*0.15 : idx;
  sceneDark = sceneDarkEma;
}

// Controlador automático (ganho/gamma/contraste/denoise)
function autoTune(){
  if(!autoChk.checked) return;
  const t=0.42;
  const err = t - (1 - sceneDark) * 0.7;
  br.value = (Math.max(1.0, Math.min(3.0, parseFloat(br.value) + err*1.6))).toFixed(2);
  gm.value = (Math.max(0.6, Math.min(1.6, 1.35 - sceneDark*0.45))).toFixed(2);
  ct.value = (Math.max(1.0, Math.min(1.8, 1.2 + sceneDark*0.45))).toFixed(2);
  dn.value = (Math.max(0.10, Math.min(0.9, 0.15 + sceneDark*0.7))).toFixed(2);
}

// Realce “visível no ecrã” (ganho + gamma + contraste)
function enhanceFrame(frame){
  const d=frame.data, gain=parseFloat(br.value), gamma=parseFloat(gm.value), contrast=parseFloat(ct.value);
  for(let i=0;i<d.length;i+=4){
    let r=d[i]*gain, g=d[i+1]*gain, b=d[i+2]*gain;
    r=255*Math.pow(r/255,1/Math.max(0.001,gamma));
    g=255*Math.pow(g/255,1/Math.max(0.001,gamma));
    b=255*Math.pow(b/255,1/Math.max(0.001,gamma));
    r=((r-128)*contrast)+128; g=((g-128)*contrast)+128; b=((b-128)*contrast)+128;
    d[i]=Math.min(255,Math.max(0,r)); d[i+1]=Math.min(255,Math.max(0,g)); d[i+2]=Math.min(255,Math.max(0,b));
  }
  return frame;
}

// Denoise temporal + estabilização (Farneback) — igual à tua base com tweaks
function temporalDenoiseWithFlow(frameImageData){
  const w=frameImageData.width,h=frameImageData.height;
  if(!cvReady){
    if(!emaFrame){ emaFrame=new ImageData(new Uint8ClampedArray(frameImageData.data),w,h); return frameImageData; }
    const alpha=0.55-sceneDark*0.2; const d=frameImageData.data, e=emaFrame.data;
    for(let i=0;i<d.length;i++) e[i]=e[i]*alpha + d[i]*(1-alpha);
    return new ImageData(new Uint8ClampedArray(e),w,h);
  }
  let src=cv.matFromImageData(frameImageData), gray=new cv.Mat();
  cv.cvtColor(src,gray,cv.COLOR_RGBA2GRAY);
  let warped=null;
  if(prevGrayOpt){
    let flow=new cv.Mat();
    cv.calcOpticalFlowFarneback(prevGrayOpt,gray,flow,0.5,3,15,3,5,1.2,0);
    const fx=new cv.Mat(), fy=new cv.Mat(); cv.extractChannel(flow,fx,0); cv.extractChannel(flow,fy,1);
    const meanFx=cv.mean(fx)[0], meanFy=cv.mean(fy)[0];
    stabOffset.x = stabChk.checked ? stabOffset.x*0.7 - meanFx*0.3 : 0;
    stabOffset.y = stabChk.checked ? stabOffset.y*0.7 - meanFy*0.3 : 0;
    if(stabChk.checked){
      const M=cv.matFromArray(2,3,cv.CV_64F,[1,0,stabOffset.x, 0,1,stabOffset.y]);
      warped=new cv.Mat();
      cv.warpAffine(src,warped,M,new cv.Size(w,h),cv.INTER_LINEAR,cv.BORDER_REFLECT);
      M.delete();
    }
    fx.delete(); fy.delete(); flow.delete();
  }
  const base=warped||src; const out=new ImageData(new Uint8ClampedArray(w*h*4),w,h);
  if(!emaFrame) emaFrame=new ImageData(new Uint8ClampedArray(base.data),w,h);
  const alpha=0.55-sceneDark*0.2; const bd=base.data, ed=emaFrame.data, od=out.data;
  for(let i=0;i<bd.length;i++){
    const af = antiflChk.checked ? 0.04 : 0;
    const a = Math.max(0.25, alpha - af);
    const v = ed[i]*a + bd[i]*(1-a);
    ed[i]=v; od[i]=v;
  }
  if(prevGrayOpt) prevGrayOpt.delete(); prevGrayOpt=gray;
  src.delete(); warped&&warped.delete();
  return out;
}


// ===== Auxiliares de OpenCV =====

// LUT gamma
function applyGammaLUT(mat, gamma){
  const g = Math.max(0.1, Math.min(5.0, gamma));
  const lut = new cv.Mat(1,256,cv.CV_8UC1);
  for(let i=0;i<256;i++){
    lut.ucharPtr(0,i)[0] = Math.max(0, Math.min(255, Math.round(255*Math.pow(i/255, 1/g)) ));
  }
  const rgb = new cv.Mat(); cv.cvtColor(mat, rgb, cv.COLOR_RGBA2RGB);
  const ch = new cv.MatVector(); cv.split(rgb, ch);
  for(let c=0;c<3;c++){ cv.LUT(ch.get(c), lut, ch.get(c)); }
  cv.merge(ch, rgb);
  cv.cvtColor(rgb, mat, cv.COLOR_RGB2RGBA);
  lut.delete(); rgb.delete(); ch.delete();
}

// Desaturar (mistura com cinzento)
function desaturate(mat, amount){
  amount = Math.max(0, Math.min(1, amount));
  const gray = new cv.Mat(); cv.cvtColor(mat, gray, cv.COLOR_RGBA2GRAY);
  const grayRGBA = new cv.Mat(); cv.cvtColor(gray, grayRGBA, cv.COLOR_GRAY2RGBA);
  cv.addWeighted(mat, 1-amount, grayRGBA, amount, 0, mat);
  gray.delete(); grayRGBA.delete();
}

// Sharpen (unsharp mask)
function sharpen(mat, strength){
  const blur=new cv.Mat(); cv.GaussianBlur(mat, blur, new cv.Size(0,0), 1.2);
  cv.addWeighted(mat, 1+strength, blur, -strength, 0, mat);
  blur.delete();
}

// CLAHE em L (LAB)
function claheL(mat, clip, tiles){
  const lab=new cv.Mat(); cv.cvtColor(mat, lab, cv.COLOR_RGBA2LAB);
  const mv=new cv.MatVector(); cv.split(lab, mv);
  const cla=new cv.CLAHE(clip, new cv.Size(tiles,tiles));
  cla.apply(mv.get(0), mv.get(0));
  cv.merge(mv, lab);
  cv.cvtColor(lab, mat, cv.COLOR_LAB2RGBA);
  mv.delete(); lab.delete(); cla.delete();
}

// Bilateral
function bilateral(mat, d=7, sigma=80){
  const tmp=new cv.Mat(); cv.cvtColor(mat, tmp, cv.COLOR_RGBA2RGB);
  const out=new cv.Mat(); cv.bilateralFilter(tmp,out,d,sigma,sigma);
  cv.cvtColor(out, mat, cv.COLOR_RGB2RGBA);
  tmp.delete(); out.delete();
}

// Converter mat → ImageData
function matToImageData(mat){
  const imgData = new ImageData(new Uint8ClampedArray(mat.data), mat.cols, mat.rows);
  return imgData;
}


// ===== Pré-processamento para IA (duas variantes) =====
function preprocessVariantsForAI(rawImageData){
  // Cria dois mats a partir do raw
  const matBoost = cv.matFromImageData(rawImageData);
  const matBal   = cv.matFromImageData(rawImageData);

  // Parâmetros adaptativos consoante escuridão
  const dark = clamp01(sceneDark);
  const gainBoost = 1.5 + dark*2.0;   // até ~3.5x
  const gainBal   = 1.2 + dark*1.2;
  const gammaBoost= 0.7 - dark*0.25;  // puxar sombras
  const gammaBal  = 0.9 - dark*0.15;
  const desatAmt  = 0.15 + dark*0.35;
  const sharpAmt  = 0.25 + dark*0.25;

  // 1) CLAHE
  claheL(matBoost, 3.0, 8);
  claheL(matBal,   2.0, 8);

  // 2) Bilateral (reduz ruído cromático)
  bilateral(matBoost, 7, 90);
  bilateral(matBal,   7, 80);

  // 3) Ganho/contraste
  cv.convertScaleAbs(matBoost, matBoost, gainBoost, 0);
  cv.convertScaleAbs(matBal,   matBal,   gainBal,   0);

  // 4) Gamma via LUT
  applyGammaLUT(matBoost, gammaBoost);
  applyGammaLUT(matBal,   gammaBal);

  // 5) Desaturar & Sharpen
  desaturate(matBoost, desatAmt);
  desaturate(matBal,   desatAmt*0.7);
  sharpen(matBoost, sharpAmt);
  sharpen(matBal,   sharpAmt*0.6);

  // Enviar para canvases
  const imgBoost = matToImageData(matBoost);
  const imgBal   = matToImageData(matBal);
  aiCanvBoost.width = imgBoost.width; aiCanvBoost.height = imgBoost.height;
  aiCanvBal.width   = imgBal.width;   aiCanvBal.height   = imgBal.height;
  aiCtxBoost.putImageData(imgBoost,0,0);
  aiCtxBal.putImageData(imgBal,0,0);

  matBoost.delete(); matBal.delete();

  return {boostCanvas: aiCanvBoost, balCanvas: aiCanvBal};
}


// ===== Propostas por movimento (ROIs) =====
function getMotionROIs(rawImageData){
  if(!cvReady) return [];
  const w=rawImageData.width, h=rawImageData.height;
  const src=cv.matFromImageData(rawImageData);
  const gray=new cv.Mat(); cv.cvtColor(src, gray, cv.COLOR_RGBA2GRAY);
  const rois=[];

  if(prevGrayOpt){
    const diff=new cv.Mat(); cv.absdiff(gray, prevGrayOpt, diff);
    const th=new cv.Mat(); cv.threshold(diff, th, 18, 255, cv.THRESH_BINARY);
    // Morfologia para agrupar blobs
    const k=cv.Mat.ones(3,3,cv.CV_8U);
    cv.morphologyEx(th, th, cv.MORPH_OPEN, k);
    cv.morphologyEx(th, th, cv.MORPH_DILATE, k);
    k.delete();

    // Contornos
    const contours=new cv.MatVector(), hier=new cv.Mat();
    cv.findContours(th, contours, hier, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);
    for(let i=0;i<contours.size();i++){
      const cnt=contours.get(i);
      const r=cv.boundingRect(cnt);
      const area=r.width*r.height;
      if(area> (w*h)*0.01){ // >=1% do frame
        // Expande ligeiro
        const padX=Math.round(r.width*0.15), padY=Math.round(r.height*0.15);
        const x=Math.max(0, r.x-padX), y=Math.max(0, r.y-padY);
        const rw=Math.min(w-x, r.width+2*padX), rh=Math.min(h-y, r.height+2*padY);
        rois.push({x,y,w:rw,h:rh, area});
      }
      cnt.delete();
    }
    contours.delete(); hier.delete(); diff.delete(); th.delete();
  }

  gray.delete(); src.delete();

  rois.sort((a,b)=>b.area-a.area);
  return rois.slice(0,3); // no máximo 3 ROI grandes
}


// ===== NMS e fusão de deteções =====
function iou(a,b){
  const ax2=a.x+a.w, ay2=a.y+a.h, bx2=b.x+b.w, by2=b.y+b.h;
  const x1=Math.max(a.x,b.x), y1=Math.max(a.y,b.y);
  const x2=Math.min(ax2,bx2), y2=Math.min(ay2,by2);
  const iw=Math.max(0, x2-x1), ih=Math.max(0, y2-y1);
  const inter=iw*ih, uni = a.w*a.h + b.w*b.h - inter;
  return uni>0 ? inter/uni : 0;
}

function nmsFuse(dets, iouThr=0.5){
  // det: {bbox:[x,y,w,h], score, class}
  dets.sort((a,b)=>b.score-a.score);
  const keep=[];
  for(let i=0;i<dets.length;i++){
    let ok=true;
    for(let j=0;j<keep.length;j++){
      if(dets[i].class===keep[j].class && iou(
        {x:dets[i].bbox[0],y:dets[i].bbox[1],w:dets[i].bbox[2],h:dets[i].bbox[3]},
        {x:keep[j].bbox[0],y:keep[j].bbox[1],w:keep[j].bbox[2],h:keep[j].bbox[3]}
      )>iouThr){ ok=false; break; }
    }
    if(ok) keep.push(dets[i]);
  }
  return keep;
}

// Suavização/Tracking simples (EMA nas caixas)
function smoothTrack(dets){
  const matched=[]; const out=[];
  for(const d of dets){
    // encontrar caixa anterior com maior IoU
    let best=null, bestIoU=0, bestIdx=-1;
    for(let i=0;i<lastBoxes.length;i++){
      const p=lastBoxes[i];
      const iouV=iou(
        {x:d.bbox[0],y:d.bbox[1],w:d.bbox[2],h:d.bbox[3]},
        {x:p.x, y:p.y, w:p.w, h:p.h}
      );
      if(iouV>bestIoU){ bestIoU=iouV; bestIdx=i; best=p; }
    }
    if(best && best.class===d.class && bestIoU>0.25){
      // EMA caixas
      const a=0.6;
      const x=best.x*a + d.bbox[0]*(1-a);
      const y=best.y*a + d.bbox[1]*(1-a);
      const w=best.w*a + d.bbox[2]*(1-a);
      const h=best.h*a + d.bbox[3]*(1-a);
      out.push({x,y,w,h,class:d.class,score:d.score,id:best.id});
      matched.push(bestIdx);
    } else {
      out.push({x:d.bbox[0],y:d.bbox[1],w:d.bbox[2],h:d.bbox[3],class:d.class,score:d.score,id:nextId++});
    }
  }
  // Atualiza lastBoxes (mantém apenas os matched + novos)
  lastBoxes = out;
  return out;
}


// ===== IA: COCO-SSD loader =====
async function ensureTFReady(){
  if(typeof tf==='undefined') return;
  if(!tfReady){
    try{
      await tf.setBackend('webgl');
    }catch(e){ /* fallback auto */ }
    await tf.ready();
    tfReady=true;
  }
}
async function loadCOCO(){
  await ensureTFReady();
  if(!cocoModel){
    cocoModel = await cocoSsd.load();
  }
}


// ===== Deteção INTELIGENTE (auto noite) =====
async function detectObjectsSmart(rawImageData){
  if(aiBusy) return; aiBusy = true;
  try{
    await loadCOCO();
    let all=[];

    // Quando escuro, usar variantes + ROIs
    if(sceneDark>0.35 && cvReady){
      const {boostCanvas, balCanvas} = preprocessVariantsForAI(rawImageData);

      // 1) Deteção nas duas versões do frame
      const predsBoost = await cocoModel.detect(boostCanvas);
      const predsBal   = await cocoModel.detect(balCanvas);
      all = all.concat(predsBoost, predsBal);

      // 2) ROIs por movimento: detetar em crops (máx 3)
      const rois = getMotionROIs(rawImageData);
      for(const r of rois){
        const {x,y,w,h} = r;
        roiCanvas.width = w; roiCanvas.height = h;
        // usar a versão mais “limpa”: balCanvas
        roiCtx.drawImage(balCanvas, x, y, w, h, 0, 0, w, h);
        const predsCrop = await cocoModel.detect(roiCanvas);
        // converter coords locais → globais
        predsCrop.forEach(p=>{
          p.bbox = [p.bbox[0]+x, p.bbox[1]+y, p.bbox[2], p.bbox[3]];
          all.push(p);
        });
      }
    } else {
      // Luz normal: detetar no próprio canvas principal (já processado para o ecrã)
      const preds = await cocoModel.detect(canvas);
      all = all.concat(preds);
    }

    // Fusão + NMS + suavização
    all = all.filter(p=>p.score>=0.35); // threshold base
    const fused = nmsFuse(all, 0.5);
    const smoothed = smoothTrack(fused);

    // Desenho
    ctx.strokeStyle='rgba(0,255,0,0.95)'; ctx.lineWidth=2; ctx.font='14px system-ui'; ctx.fillStyle='#0f0';
    for(const b of smoothed){
      ctx.strokeRect(b.x, b.y, b.w, b.h);
      ctx.fillText(`${b.class} ${b.score.toFixed(2)}`, b.x+4, Math.max(12, b.y-6));
    }

    // Confiança global — usa média das 3 melhores
    smoothed.sort((a,b)=>b.score-a.score);
    const top = smoothed.slice(0,3);
    if(top.length){
      const avg = top.reduce((s,o)=>s+o.score,0)/top.length;
      confScore = confScore*0.7 + avg*0.3;
    } else {
      confScore = confScore*0.85 - 0.02;
    }

  } catch(e){
    // falha silenciosa para não quebrar o loop
    // console.warn('IA smart error', e);
  } finally { aiBusy=false; }
}


// ===== Ecrã — modos (mantidos) =====
function drawEdges(imgData){
  if(!cvReady) return;
  let src=cv.matFromImageData(imgData), gray=new cv.Mat(), edges=new cv.Mat();
  cv.cvtColor(src,gray,cv.COLOR_RGBA2GRAY);
  cv.Canny(gray,edges,50,150);
  cv.cvtColor(edges,edges,cv.COLOR_GRAY2RGBA);
  cv.imshow(canvas,edges);
  src.delete(); gray.delete(); edges.delete();
}

function drawScreenPro(imgData){
  if(!cvReady) return;
  let src=cv.matFromImageData(imgData), gray=new cv.Mat();
  cv.cvtColor(src,gray,cv.COLOR_RGBA2GRAY);
  cv.bilateralFilter(gray,gray,9,75,75);
  let clahe=new cv.Mat(), claheObj=new cv.CLAHE(2.0,new cv.Size(8,8));
  claheObj.apply(gray,clahe);
  if(sceneDark>0.4) cv.equalizeHist(clahe,clahe);
  let edges=new cv.Mat();
  cv.Canny(clahe,edges,parseInt(cLo.value),parseInt(cHi.value));
  let kernel=cv.Mat.ones(3,3,cv.CV_8U);
  cv.morphologyEx(edges,edges,cv.MORPH_CLOSE,kernel); kernel.delete();

  let contours=new cv.MatVector(), hierarchy=new cv.Mat();
  cv.findContours(edges,contours,hierarchy,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE);
  const minArea=(parseInt(aMin.value,10)/100)*(canvas.width*canvas.height);
  const arMinV=parseFloat(arMin.value), arMaxV=parseFloat(arMax.value);
  let best=null, bestScore=-1;

  for(let i=0;i<contours.size();i++){
    const cnt=contours.get(i); const peri=cv.arcLength(cnt,true); const approx=new cv.Mat();
    cv.approxPolyDP(cnt,approx,0.02*peri,true);
    if(approx.rows===4 && cv.isContourConvex(approx)){
      const rect=cv.boundingRect(approx); const area=rect.width*rect.height; const ar=rect.width/rect.height;
      if(area>=minArea && ar>=arMinV && ar<=arMaxV){
        const score=area;
        if(score>bestScore){ if(best) best.delete(); best=approx; bestScore=score; } else { approx.delete(); }
      } else { approx.delete(); }
    } else { approx.delete(); }
    cnt.delete();
  }

  if(best){
    confScore = Math.max(0, Math.min(1, bestScore/(canvas.width*canvas.height)));
    ctx.lineWidth=4; ctx.strokeStyle='rgba(0,255,0,0.95)';
    ctx.beginPath();
    const pts=[];
    for(let i=0;i<4;i++){ pts.push({x:best.intPtr(i,0)[0], y:best.intPtr(i,0)[1]}); }
    pts.sort((a,b)=>a.x+a.y - (b.x+b.y));
    const [p0,p1,p2,p3] = [pts[0], pts[1].x<pts[2].x?pts[1]:pts[2], pts[1].x<pts[2].x?pts[2]:pts[1], pts[3]];
    ctx.moveTo(p0.x,p0.y); ctx.lineTo(p1.x,p1.y); ctx.lineTo(p3.x,p3.y); ctx.lineTo(p2.x,p2.y); ctx.closePath(); ctx.stroke();
    lastModeAuto='screenPro';
  } else {
    confScore = Math.max(0, confScore*0.9 - 0.01);
  }

  src.delete(); gray.delete(); clahe.delete(); edges.delete(); contours.delete(); hierarchy.delete();
  if(best) best.delete();
}

function drawScreenHough(imgData){
  if(!cvReady) return;
  let src=cv.matFromImageData(imgData), gray=new cv.Mat(), edges=new cv.Mat();
  cv.cvtColor(src,gray,cv.COLOR_RGBA2GRAY);
  let clahe=new cv.Mat(), claheObj=new cv.CLAHE(2.0,new cv.Size(8,8));
  claheObj.apply(gray,clahe);
  cv.Canny(clahe,edges,parseInt(cLo.value),parseInt(cHi.value));
  let lines=new cv.Mat();
  cv.HoughLinesP(edges,lines,1,Math.PI/180,70,80,10);
  ctx.lineWidth=3; ctx.strokeStyle='rgba(0,255,0,0.9)';
  for(let i=0;i<lines.rows;i++){
    const ptr=lines.intPtr(i,0);
    const x1=ptr[0], y1=ptr[1], x2=ptr[2], y2=ptr[3];
    ctx.beginPath(); ctx.moveTo(x1,y1); ctx.lineTo(x2,y2); ctx.stroke();
  }
  confScore = Math.max(confScore*0.9, lines.rows>6 ? 0.5 : 0.2);
  lastModeAuto='screenHough';
  src.delete(); gray.delete(); edges.delete(); lines.delete();
}

function chooseScreenMode(){ return confScore>0.7 ? lastModeAuto : (lastModeAuto==='screenPro'?'screenHough':'screenPro'); }


// ===== Loop =====
async function loop(){
  if(!started) return;
  const vw=video.videoWidth||canvas.width, vh=video.videoHeight||canvas.height;
  if(canvas.width!==vw||canvas.height!==vh){
    canvas.width=vw; canvas.height=vh;
    aiCanvBoost.width = aiCanvBal.width = roiCanvas.width = vw;
    aiCanvBoost.height= aiCanvBal.height= roiCanvas.height= vh;
  }

  updateFPS();
  ctx.drawImage(video,0,0,canvas.width,canvas.height);

  // RAW frame para análise e IA
  const raw = ctx.getImageData(0,0,canvas.width,canvas.height);
  analyzeBrightnessAdvanced(raw);
  autoTune();

  // Frame para o ecrã (visível)
  let frame = new ImageData(new Uint8ClampedArray(raw.data), raw.width, raw.height);
  frame = enhanceFrame(frame);
  frame = temporalDenoiseWithFlow(frame);
  ctx.putImageData(frame,0,0);

  // Modo UI/auto e desenho de ecrã
  let mode=modeSel.value;
  if(autoChk.checked && (mode==='screen'||mode==='screenPro'||mode==='screenHough')){
    mode = chooseScreenMode();
  }
  if(mode==='edges'){ drawEdges(frame); }
  else if(mode==='screen'||mode==='screenPro'){ drawScreenPro(frame); }
  else if(mode==='screenHough'){ drawScreenHough(frame); }

  // IA Objetos/Pessoas — totalmente automática no escuro (sem depender do select)
  // Se o utilizador escolheu "off", ainda assim ativamos IA em escuridão alta para robustez.
  const wantAI = (mode==='person'||mode==='objects'||sceneDark>0.35);
  if(wantAI){
    await detectObjectsSmart(raw);
  }

  confOut.textContent = Math.max(0, Math.min(1, confScore)).toFixed(2);
  requestAnimationFrame(loop);
}


// ===== Start (gesto) =====
startBtn.addEventListener('click', async ()=>{
  try{
    await initCamera();
    // Prepara TF backend cedo
    ensureTFReady();
    gate.style.display='none'; ui.style.display='block';
    started = true; requestAnimationFrame(loop);
  } catch(e){
    alert('Não consegui aceder à câmara. Usa HTTPS/localhost e permite a câmara. Detalhe: '+e);
  }
});

// ===== OpenCV ready =====
if(typeof cv!=='undefined'){ cv['onRuntimeInitialized']=()=>{ cvReady=true; }; }
