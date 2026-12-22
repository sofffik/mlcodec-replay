"""Interactive, self-contained Replay Studio. No third-party browser dependencies.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0 (LICENSE.md).
"""
PAGE = r"""<!DOCTYPE html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>MLCodec Replay · История обучения</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f5f8;color:#182638;font:14px/1.45 system-ui,sans-serif;--green:#007c65;--blue:#2351c7;--line:#e0e6ec;--grey:#546579}
header,.row,.bar,.actions,.brand,.pill,.legend{display:flex;align-items:center;gap:12px}.row,.bar{justify-content:space-between;flex-wrap:wrap}
header{background:#142639;color:white;justify-content:space-between;padding:17px max(4vw,calc((100% - 1350px)/2));flex-wrap:wrap}
.brand{font-size:19px;font-weight:700;letter-spacing:-.5px}.brand span{color:#79e2c6}.brand small{font-weight:500;letter-spacing:0;color:#b6c9da}
header .pill{background:#ffffff12;color:#e1eaf4;font-size:12px}header button{background:transparent;border-color:#617285;color:white}
main{max-width:1350px;margin:28px auto 48px;width:92%}h1,h2,h3,p{margin:0}h1{font-size:clamp(24px,3vw,32px);font-weight:680;letter-spacing:-1px}
h2{font-size:17px;letter-spacing:-.35px}small,.sub,.legend,dt,footer{color:var(--grey);font-size:12px}small,.sub{display:block}
button,select,input{color:inherit;background:white;border:1px solid #cfd8e2;border-radius:8px;font:inherit;padding:8px 12px;max-width:100%}
button,select{cursor:pointer;font-size:13px;font-weight:550}button:hover{border-color:var(--green);color:var(--green);background:#f2fbf8}
button:disabled{cursor:default;opacity:.55}.primary,.primary:hover{background:var(--green);color:white;border-color:var(--green)}.primary:hover{background:#076451}
button:focus-visible,input:focus-visible,select:focus-visible{outline:3px solid #80b9fe;outline-offset:2px}
.card{background:white;border:1px solid var(--line);border-radius:14px;box-shadow:0 2px 3px #10294b04;padding:20px;min-width:0}
.stats,.grid{display:grid;gap:16px;margin:18px 0}.stats{grid-template-columns:repeat(4,1fr)}.stats .card{padding:15px 18px}
.stats b{font-size:22px;font-weight:640;display:block;letter-spacing:-.5px;margin-top:4px;font-variant-numeric:tabular-nums}
.grid{grid-template-columns: minmax(0,2.35fr) minmax(290px,1fr);align-items:start}
.pill{border-radius:20px;background:#eaf0fb;color:#265496;gap:7px;font-size:12px;font-weight:600;padding:5px 10px}
.ok{background:#e2f6ee;color:#046b56}.warn{background:#fff0dd;color:#913e13}.muted{background:#eef1f5;color:var(--grey)}
#branch{max-width:min(100%,375px);text-overflow:ellipsis}#metric,#study{max-width:220px;text-overflow:ellipsis}
#chart{width:100%;height:clamp(215px,21vw,305px);display:block;overflow:visible;cursor:crosshair;touch-action:pan-y}
.legend{gap:16px;flex-wrap:wrap;margin-top:12px}.legend i{display:inline-block;width:15px;height:3px;vertical-align:middle;background:var(--green);margin-right:6px}
.legend .compare{background:#94aac6}.scrub{display:flex;gap:10px;align-items:center;margin-top:4px}.scrub input[type=range]{min-width:30px;flex:1;padding:0;accent-color:var(--green);cursor:pointer}
#number{width:100px;font-size:13px}.scrub button{font-size:17px;line-height:1;padding:9px 12px}
.actions{flex-wrap:wrap;gap:8px}#step{font-size:26px;font-weight:680;letter-spacing:-1px}dl{margin:12px 0 15px;max-height:310px;overflow:auto}
dl div{display:flex;justify-content:space-between;gap:10px;align-items:baseline;padding:8px 0;border-bottom:1px solid #eff2f5}
dd{margin:0;text-align:right;font-weight:600;font-variant-numeric:tabular-nums}dd,dt,#error,#details,#feedback{overflow-wrap:anywhere}
#details{margin:4px 0 10px}#error{color:#9b3b19;font-size:13px;margin-bottom:10px}
.table{overflow:auto;margin-top:16px}table{width:100%;text-align:left;border-collapse:collapse;font-size:13px;font-variant-numeric:tabular-nums}
th{background:#f5f7fa;color:#45566c;font-size:12px;font-weight:550;white-space:nowrap}td,th{padding:11px;border-bottom:1px solid #e9edf2}
td:last-child,th:last-child{text-align:right}td button{font-size:12px;padding:6px 9px}.winner{color:var(--green);font-weight:650}.selected{background:#effaf6}
#ranking{margin-bottom:18px}#list td:first-child{max-width:360px;overflow-wrap:anywhere}#list button{text-align:left;overflow-wrap:anywhere}
#code{white-space:pre-wrap;overflow-wrap:anywhere;background:#172a3a;color:#d2f4e9;font:13px/1.6 monospace;padding:16px;border-radius:9px}
dialog{border:1px solid var(--line);border-radius:16px;max-width:min(92vw,680px);width:100%;padding:24px;color:inherit}dialog::backdrop{background:#14263969}
dialog label{display:block;margin:16px 0 5px}dialog input,dialog select{width:100%}dialog .actions{margin-top:18px}
footer{margin:18px 0}#feedback{position:fixed;bottom:20px;left:50%;transform:translateX(-50%);background:#162d43;color:white;padding:12px 22px;border-radius:10px;max-width:min(620px,92vw);z-index:3}
[hidden]{display:none!important}
@media(max-width:880px){.grid{grid-template-columns:1fr}.stats{grid-template-columns:repeat(2,1fr)}.stats,.grid{gap:10px}.card{padding:16px}.stats .card{padding:12px}.stats b{font-size:18px}main{margin-top:18px}.bar>*{min-width:0}#branch{width:100%}header{gap:8px}.brand{font-size:17px}}
.panel{margin:18px 0}.panel .sub,#ranking .sub{margin-top:4px;overflow-wrap:anywhere}
#compare,#part{max-width:min(100%,230px);text-overflow:ellipsis}
#pairReadout{font-size:13px;margin-top:10px;padding:9px 12px;background:#edf5ff;color:#23476c;border-radius:7px;overflow-wrap:anywhere}
#tree{overflow:auto;max-height:370px;margin-top:18px}.lanes{display:grid;grid-template-columns:minmax(185px,29%) 1fr 140px;min-width:620px;position:relative;align-items:center}
.lanes button{white-space:nowrap;text-overflow:ellipsis;text-align:left;overflow:hidden;background:#f5f7fa;border-color:transparent;padding:8px 10px}
.lanes button.active{color:#006857;background:#dff6ef;border-color:#9bdcca}.lanes button:hover{color:#095493;border-color:#96bfdf}
.lanes svg{display:block;width:100%;height:100%}.lane-info{text-align:right;font-size:12px;color:var(--grey);font-variant-numeric:tabular-nums}
#storage{display:grid;grid-template-columns:1fr 1fr;gap:30px;align-items:center}
#allocation{height:16px;border-radius:5px;background:#d5e0eb;display:flex;overflow:hidden;margin:14px 0}
#disk{font-size:24px;font-weight:620}#ratio{margin-bottom:4px;font-size:16px;color:var(--green)}
#allocation span{display:block;background:var(--green)}#allocation span+span{background:#5387cf}
#layers .table,#incidents .table{max-height:410px}#layers th,#incidents th{position:sticky;top:0;z-index:1}
#heat td:first-child,#incidents td:first-child{overflow-wrap:anywhere;min-width:140px;max-width:350px}
#heat td:first-child{font:12px/1.5 monospace}#heat td:not(:first-child){text-align:right;white-space:nowrap}
#heat th:not(:first-child){text-align:right}#heat td{border:2px solid white;padding:8px 12px}
#heatName{font-size:14px;font-weight:550;color:#36536e;overflow-wrap:anywhere;margin:11px 0 4px}
#heatScale{display:inline-block;width:74px;height:10px;border-radius:3px;background:linear-gradient(90deg,#f6fafc,#96dbcc,#007c65);margin:0 7px;vertical-align:middle}
#partBar{margin-top:14px}#incidents .actions{justify-content:flex-end;margin-top:12px}
@media(max-width:760px){#storage{grid-template-columns:1fr;gap:10px}.actions>input{max-width:100%}.lanes{min-width:550px}}
</style></head>
<body>
<header><div class="brand"><svg width="34" height="34" viewBox="0 0 40 40" aria-hidden="true">
<rect width="40" height="40" rx="11" fill="#7de4c8"/><path d="M20 10L7 20l13 10V10zm13 0L20 20l13 10V10z" fill="#142639"/></svg>
<div>MLCodec <span>Replay</span></div><small>1.3</small></div>
<div class="actions"><span class="pill" id="mode"></span><button id="reload" hidden>Обновить</button><button id="verify" hidden>Проверить историю</button></div></header>
<main>
<noscript>Для выбора веток и шагов откройте этот файл в браузере с JavaScript.</noscript>
<div class="bar"><div><h1>История обучения</h1><p id="model" class="sub"></p></div><select id="branch" aria-label="Ветка"></select></div>
<section class="stats" id="stats" aria-label="Сводка"></section>
<div class="grid">
<section class="card"><div class="row"><h2>Динамика по шагам</h2><div class="actions"><select id="compare" aria-label="Ветка для сравнения"></select><select id="metric" aria-label="Метрика"></select></div></div>
<div class="legend"><span><i></i>Выбранная ветка</span><span id="compareKey"><i class="compare"></i><span id="compareTitle">Остальные ветки</span></span>
<span style="margin-left:auto" id="point"></span></div>
<svg id="chart" role="img" aria-label="График метрики"></svg>
<div id="pairReadout" hidden></div><div class="scrub"><button id="prev" aria-label="Назад">‹</button><input type="range" id="range" min="0" aria-label="Перемотка">
<button id="next" aria-label="Вперёд">›</button><input type="number" id="number" aria-label="Номер шага"></div></section>
<section class="card"><div class="row"><span id="step"></span><span id="health" class="pill"></span></div>
<p id="details" class="sub"></p><div id="error"></div><dl id="fields"></dl>
<div class="actions"><button id="fork" class="primary" hidden>Новая ветка</button><button id="diff" hidden>Сравнить</button>
<button id="recover" hidden>Восстановить ветку</button>
<button id="export" hidden>Скачать NPZ</button><button id="restore" class="primary">Код восстановления</button></div></section></div>
<section class="card" id="ranking"><div class="bar"><div><h2>Подбор параметров</h2><p id="goal" class="sub"></p></div><select id="study" aria-label="Серия экспериментов"></select></div>
<div class="table"><table id="trials"></table></div></section>
<section class="card panel">
<div class="row"><h2>Дерево веток</h2><span class="pill muted" id="span"></span></div>
<p class="sub">Линии расходятся после последнего общего состояния. Нажмите на название ветки для перехода к её концу.</p>
<div id="tree"></div></section>
<section class="card panel" id="layers">
<div class="row"><h2>Изменения по слоям</h2><button id="compareLayers" hidden>Выбрать шаги</button></div>
<p id="heatName"></p><p class="sub" id="heatInfo"></p>
<div id="layerData" hidden>
<div class="row" id="partBar"><div class="actions"><select id="part" aria-label="Компонент состояния"></select>
<select id="sortHeat" aria-label="Сортировка слоёв"><option value="mean_abs">По среднему |Δ|</option><option value="max_abs">По максимуму |Δ|</option><option value="changed">По числу изменений</option></select>
<input type="search" id="layerFilter" placeholder="Найти слой" aria-label="Поиск слоя"></div>
<small>0<span id="heatScale"></span>Максимум столбца</small></div>
<div class="table"><table id="heat"></table></div>
<p class="sub">В первом столбце с цветом шкала идёт от 0 до 100% изменённых значений. Для среднего и максимума |Δ| предел шкалы равен наибольшему значению соответствующего столбца.</p>
</div></section>
<section class="card panel" id="incidents">
<div class="row"><h2>Журнал аномалий</h2><span class="pill" id="incidentCount"></span></div>
<p id="eventHelp" class="sub"></p>
<div id="eventData">
<div class="table"><table><thead><tr><th>Исходная ветка</th><th>Шаг попытки</th><th>Причина</th><th>Действие</th><th>LR</th><th>Затухание весов</th><th>Переход</th></tr></thead><tbody id="eventRows"></tbody></table></div>
<div id="eventNav" class="actions"><button id="newer">Новее</button><span id="page"></span><button id="older">Раньше</button></div></div>
</section>
<section class="card panel" id="storage">
<div><h2>Хранение истории</h2><div id="disk"></div><div id="allocation"></div>
<div class="legend"><span><i></i><span id="objects"></span></span><span><i style="background:#5387cf"></i><span id="database"></span></span><span id="otherFiles"></span></div></div>
<div><h3 id="ratio"></h3><p id="raw" class="sub"></p><p id="shared" class="sub"></p><p id="links" class="sub"></p>
<p class="sub">База сравнения — полные веса и состояние оптимизатора для каждого уникального шага. Размер на диске включает также индекс и контекст обучения.</p></div>
</section>
<section class="card"><div class="row"><h2>Ветки обучения</h2><input id="filter" type="search" placeholder="Найти ветку" aria-label="Поиск ветки"></div>
<div class="table"><table><thead><tr><th>Ветка</th><th>Диапазон</th><th>Полных снимков</th><th>Проверка</th><th></th></tr></thead><tbody id="list"></tbody></table></div></section>
<footer id="note"></footer>
</main>
<dialog id="modal"><div class="row"><h2 id="title"></h2><button id="close" aria-label="Закрыть">Закрыть</button></div><div id="body"></div><p id="problem" role="alert"></p></dialog>
<div role="status" id="feedback" hidden></div>
<script>
'use strict';
const live=/*LIVE*/false;
let data=/*SNAPSHOT*/null;
const $=id=>document.getElementById(id);
const txt=(id,value)=>$(id).textContent=value;
const esc=x=>String(x).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const num=n=>!Number.isFinite(n)?'—':n.toLocaleString('ru-RU',{maximumSignificantDigits:6});
const bytes=n=>{
  if(n==null)return '—';
  const power=n<1024?0:Math.min(4,Math.floor(Math.log2(n)/10));
  return num(+(n/1024**power).toFixed(2))+' '+['Б','КиБ','МиБ','ГиБ','ТиБ'][power]
};
const end=b=>b.steps[b.steps.length-1][0], node=pair=>data.nodes[pair[1]];
const options=(id,values,labels=values)=>{$(id).replaceChildren(...values.map((v,i)=>new Option(labels[i],v)))};
const pill=(s,style='')=>'<span class="pill '+style+'">'+esc(s)+'</span>';
let active,position,metric,axis,studies,timer;
function notify(s){
  if($('modal').open){txt('problem',s);return}
  txt('feedback',s);$('feedback').hidden=false;clearTimeout(timer);timer=setTimeout(()=>$('feedback').hidden=true,5200)
}
function handle(id,fn){
  $(id).onclick=async()=>{const btn=$(id);btn.disabled=true;
    try{await fn()}catch(e){notify(e.message)}finally{btn.disabled=false}}
}
async function post(payload){
  const r=await fetch('action',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
  if(!r.ok)throw new Error((await r.json()).error);
  return payload.op==='export'?r.blob():r.json()
}
function load(name,step){
  const count=Object.keys(data.nodes).length;
  const bad=data.branches.reduce((a,b)=>a+Object.keys(b.errors).length,0);
  txt('mode',live?'Локальная сессия':'Автономный отчёт');
  txt('model',data.optimizer+'   ·   '+num(data.parameters)+' параметров'+
    (data.history_version===2?'   ·   Адаптивное сжатие':''));
  txt('note',live?'Запросы обрабатываются на этом компьютере. При выборе шага модель в процессе обучения не меняется.':
      'Снимок истории без весов. Для сравнения тензоров, создания веток и экспорта NPZ запустите mlcodec-replay ui ПУТЬ --open.');
  const stats=[['Ветки',data.branches.length],['Уникальные состояния',num(count)],['История с индексом',bytes(data.size)],
    ['Целостность',data.verified?(bad?'Ошибок · '+bad:'Проверено'):'Не проверено']];
  $('stats').innerHTML=stats.map(([k,v])=>'<div class="card"><small>'+k+'</small><b>'+v+'</b></div>').join('');
  options('branch',data.branches.map(b=>b.name));
  studies=[...new Set(data.trials.map(t=>t.study))];
  options('study',studies,studies.map((s,i)=>'Серия '+(studies.length-i)));
  $('ranking').hidden=!studies.length;
  storage();eventPage=0;events();
  showHeat(data.layers,{branch:data.active,step:data.cursor-1},{branch:data.active,step:data.cursor});
  select(name,step)
}
function select(name,step){
  active=data.branches.find(b=>b.name===name)||data.branches[0];$('branch').value=active.name;
  const steps=active.steps;
  position=steps.findIndex(p=>p[0]===step);if(position<0)position=steps.length-1;
  $('range').max=steps.length-1;$('number').min=steps[0][0];$('number').max=end(active);
  const keys=[...new Set(steps.flatMap(p=>Object.keys(node(p).metrics)))];
  const labels=keys.concat(['Размер записи','LR первой группы']);
  const values=keys.map(k=>'m'+k).concat(['size','lr']);
  options('metric',values,labels);
  $('metric').value=values.includes(metric)?metric:keys.includes('val_loss')?'mval_loss':values[0];
  metric=$('metric').value;
  $('filter').value='';
  const other=data.branches.map((z,i)=>i).filter(i=>data.branches[i]!==active);
  options('compare',['-1',...other],['Сравнить со всеми',...other.map(i=>data.branches[i].name)]);
  $('compare').hidden=!other.length;
  branches();lineage();rank();draw();move(position)
}
function move(i){
  position=Math.max(0,Math.min(active.steps.length-1,i));
  const pair=active.steps[position],n=node(pair),step=pair[0],error=active.errors[step];
  $('range').value=position;$('number').value=step;
  $('prev').disabled=!position;$('next').disabled=position===active.steps.length-1;
  txt('step','Шаг '+step);
  txt('health',error?'Ошибка':data.verified?'Проверен':'Без проверки');
  $('health').className='pill '+(error?'warn':data.verified?'ok':'muted');
  txt('details',(n.base?'Полный снимок':'Градиент и поправки')+' · '+bytes(n.size));
  txt('error',error||'');
  const fields=[['LR первой группы',num(n.lr)],...Object.entries(n.metrics).map(([k,v])=>[k,num(v)]),
    ['Контекст обучения',n.context?'Сохранён':'Нет']];
  if(n.codecs&&!error){
    const labels={dense:'Плотные градиенты',sparse:'Разреженные градиенты',correction:'Поправки к прогнозу',
      delta:'Разница с прошлым шагом',predicted:'Точный прогноз',unchanged:'Без изменений'};
    for(const [key,label] of Object.entries(labels)){
      const size=n.codecs[key];
      if(size)fields.push([label,key==='predicted'||key==='unchanged'?num(size/8)+' шт. · '+bytes(size):bytes(size)])
    }
  }
  $('fields').innerHTML=fields.map(([k,v])=>'<div><dt>'+esc(k)+'</dt><dd>'+esc(v)+'</dd></div>').join('');
  const v=value(pair),x=axis.x(step);
  txt('point',metric==='size'?bytes(v):num(v));compareAt(step,v);
  $('cursor').setAttribute('x1',x);$('cursor').setAttribute('x2',x);
  $('dot').setAttribute('cx',x);$('dot').setAttribute('cy',v==null?-10:axis.y(v));
  $('dot').style.display=v==null?'none':''
}
function value(p){
  const n=node(p);
  if(!metric.startsWith('m'))return n[metric];
  const key=metric.slice(1);
  return Object.prototype.hasOwnProperty.call(n.metrics,key)?n.metrics[key]:null
}
function draw(){
  const svg=$('chart'),w=Math.max(240,svg.clientWidth),h=svg.clientHeight||240;
  svg.setAttribute('viewBox','0 0 '+w+' '+h);
  const l=72,r=w-22,b=h-30,t=17,start=active.steps[0][0],last=end(active);
  let low=Infinity,high=-Infinity;
  const pair=data.branches[Number($('compare').value)];
  const groups=pair?[pair,active]:[...data.branches.filter(z=>z!==active),active];
  txt('compareTitle',pair?'Сравниваемая ветка':'Остальные ветки');
  for(const z of groups)for(const p of z.steps){
    const v=value(p);
    if(p[0]>=start&&p[0]<=last&&Number.isFinite(v)){low=Math.min(low,v);high=Math.max(high,v)}
  }
  if(low===Infinity){low=0;high=1}
  if(low===high){const d=Math.abs(low*.08)||1;low-=d;high+=d}
  const x=i=>l+(i-start)*(r-l)/Math.max(1,last-start),y=v=>b-(v-low)*(b-t)/(high-low);
  axis={x,y,l,r,start,last};
  const label=(xx,yy,s,a)=>'<text x="'+xx+'" y="'+yy+'" text-anchor="'+a+'" fill="#61748a" font-size="11">'+esc(s)+'</text>';
  let out='';
  for(let i=0;i<=4;i++){
    const v=low+(high-low)*i/4,yy=y(v),f=metric==='size'?bytes(v):v.toLocaleString('ru-RU',{maximumSignificantDigits:3});
    out+='<path d="M'+l+' '+yy+'H'+r+'" stroke="#e0e6eb" stroke-dasharray="3 4"/>'+label(l-9,yy+4,f,'end')
  }
  const ticks=Math.min(w<420?3:6,last-start);
  for(let i=0;i<=ticks;i++){const n=start+Math.round((last-start)*i/(ticks||1));out+=label(x(n),b+21,n,'middle')}
  $('compareKey').hidden=groups.length===1;
  for(const z of groups){
    let path='',pen=false;
    for(const p of z.steps){
      if(p[0]<start||p[0]>last)continue;
      const v=value(p);
      if(!Number.isFinite(v)){pen=false;continue}
      path+=(pen?'L':'M')+x(p[0]).toFixed(2)+' '+y(v).toFixed(2);pen=true
    }
    out+='<path d="'+path+'" fill="none" stroke-linejoin="round" '+(z===active?'stroke="#007c65" stroke-width="2.8"':'stroke="#94aac6" stroke-opacity=".72" stroke-width="1.35"')+'/>'
  }
  svg.innerHTML=out+'<line id="cursor" y1="'+t+'" y2="'+b+'" stroke="#037760" stroke-dasharray="4 3"/><circle id="dot" r="5.5" fill="#007c65" stroke="white" stroke-width="2"/>'
}
function nearest(step){
  let lo=0,hi=active.steps.length-1;
  while(lo<hi){let mid=(lo+hi)>>1;if(active.steps[mid][0]<step)lo=mid+1;else hi=mid}
  return lo
}
function locate(e){
  const a=axis,px=e.clientX-$('chart').getBoundingClientRect().left;
  move(nearest(Math.round(a.start+(a.last-a.start)*(px-a.l)/(a.r-a.l))))
}
function rank(){
  if(!studies.length)return;
  const trials=data.trials.filter(t=>t.study===$('study').value).reverse(),z=trials[0];
  trials.sort((a,b)=>a.score==null?Number(b.score!=null):b.score==null?-1:(a.score-b.score)*(z.mode==='min'?1:-1));
  const start=z.step-z.horizon;
  txt('goal',(z.strategy==='bayes'?'Байесовский поиск':'Перебор сетки')+'   ·   Шаги '+start+' → '+(start+z.target_horizon)+
    '   ·   '+(z.mode==='min'?'Минимизация':'Максимизация')+'   ·   Оценка после последнего обновления');
  const keys=Object.keys(z.params);
  $('trials').innerHTML='<thead><tr><th>Место</th>'+keys.map(k=>'<th>'+esc(k)+'</th>').join('')+'<th>Обновления</th><th>Оценка</th><th>Ветка</th></tr></thead><tbody>'+
    trials.map((t,i)=>'<tr class="'+(t.branch===active.name?'selected':'')+'"><td>'+(i===0&&t.score!=null?pill('1 · Лучшая','ok'):t.score==null?'—':i+1)+'</td>'+
       keys.map(k=>'<td>'+esc(JSON.stringify(t.params[k]))+'</td>').join('')+'<td>'+num(t.horizon)+' / '+num(t.target_horizon)+'</td><td class="'+(!i?'winner':'')+'">'+
       (t.pruned?pill('Прервана','warn'):num(t.score))+'</td>'+
       '<td><button title="'+esc(t.branch)+'" data-index="'+i+'">'+(active.name===t.branch?'Выбрана':'Открыть')+'</button></td></tr>').join('')+'</tbody>';
  $('trials').querySelectorAll('button').forEach(btn=>btn.onclick=()=>{let t=trials[btn.dataset.index];select(t.branch,t.step)})
}
function branches(){
  const filter=$('filter').value.toLowerCase();
  $('list').innerHTML=data.branches.map((z,i)=>{
    if(!z.name.toLowerCase().includes(filter))return '';
    const errors=Object.keys(z.errors);
    return '<tr class="'+(z===active?'selected':'')+'"><td>'+esc(z.name)+'</td><td>'+num(z.steps[0][0])+' – '+num(end(z))+'</td><td>'+z.steps.filter(p=>node(p).base).length+
      '</td><td>'+(errors.length?pill('С шага '+errors[0],'warn'):data.verified?pill('Готово','ok'):pill('Не проверено','muted'))+
      '</td><td><button data-index="'+i+'">К концу</button></td></tr>'
  }).join('');
  $('list').querySelectorAll('button').forEach(btn=>btn.onclick=()=>select(data.branches[btn.dataset.index].name))
}
function lineage(){
  const list=data.branches,rows=[...list].sort((a,b)=>a.lane-b.lane),ids=new Map(list.map((z,i)=>[z,i]));
  let start=Infinity,last=-Infinity;
  for(const b of list){start=Math.min(start,b.steps[0][0]);last=Math.max(last,end(b))}
  txt('span','Шаги '+start+' – '+last);
  const x=s=>14+572*(s-start)/Math.max(1,last-start),y=b=>b.lane*44+22;
  let lines='',labels='';
  for(const z of rows){
    const index=ids.get(z),parent=list[z.shared_with],head=end(z);
    const left=x(parent?z.shared_step:z.steps[0][0]),right=x(head),row=y(z);
    const color=z===active?'#007c65':'#87a4c2';
    const bend=Math.min(20,(right-left)/2);
    const path=parent?'M'+left+','+y(parent)+' C'+left+','+row+' '+left+','+row+' '+(left+bend)+','+row:'M'+left+','+row;
    lines+='<path d="'+path+' H'+right+'" fill="none" stroke="'+color+'" stroke-width="'+(z===active?3:1.8)+'" vector-effect="non-scaling-stroke"/>';
    if(parent)lines+='<circle cx="'+left+'" cy="'+y(parent)+'" r="3" fill="#5387cf"/>';
    lines+='<circle cx="'+right+'" cy="'+row+'" r="5" fill="'+color+'" stroke="white" stroke-width="1.5"/>';
    const description=parent?'Общая история с «'+parent.name+'» до шага '+z.shared_step:'Начало истории';
    labels+='<button class="'+(z===active?'active':'')+'" style="grid-column:1;grid-row:'+(z.lane+1)+'" title="'+esc(z.name+' · '+description)+'" data-index="'+index+'">'+esc(z.name)+'</button>'+
      '<span class="lane-info" style="grid-column:3;grid-row:'+(z.lane+1)+'">'+(parent?'Общий '+num(z.shared_step):'Старт '+num(z.steps[0][0]))+' · '+num(head)+'</span>'
  }
  $('tree').innerHTML='<div class="lanes" style="grid-template-rows:repeat('+rows.length+',44px)">'+labels+
      '<svg style="grid-area:1/2/-1/3" viewBox="0 0 600 '+rows.length*44+'" preserveAspectRatio="none" role="img" aria-label="Общие шаги веток">'+lines+'</svg></div>';
  $('tree').querySelectorAll('button').forEach(btn=>btn.onclick=()=>select(list[btn.dataset.index].name))
}
function storage(){
  const info=data.storage,total=info.disk_bytes,rest=Math.max(0,total-info.index_bytes-info.object_bytes);
  const proportion=v=>100*Math.max(0,Math.min(1,v/Math.max(1,total)));
  txt('disk',bytes(total));
  $('allocation').innerHTML='<span style="width:'+proportion(info.object_bytes)+'%"></span><span style="width:'+proportion(info.index_bytes)+'%"></span>';
  txt('objects','Состояния · '+bytes(info.object_bytes));txt('database','Индекс · '+bytes(info.index_bytes));
  txt('otherFiles',rest?'Прочее · '+bytes(rest):'');
  const ratio=info.ratio;
  txt('ratio',!Number.isFinite(ratio)||ratio<=0?'Нет базы сравнения':(info.estimated?'Оценка сжатия · ':'Коэффициент сжатия · ')+
      num(+ratio.toPrecision(3))+'×'+(ratio<1?'   ·   Объём выше базового':''));
  txt('links',info.hardlink_bytes?'Объём повторно использованных файлов · '+bytes(info.hardlink_bytes):'');
  txt('raw','Полные состояния без сжатия · '+bytes(info.raw_bytes));
  txt('shared','Уникальных состояний · '+num(info.unique_nodes)+'   ·   Общих для нескольких веток · '+num(info.shared_nodes))
}
let heatReport, eventPage=0;
function showHeat(report,left,right){
  heatReport=report;
  $('layerData').hidden=!report;
  if(!report){
    txt('heatName','');
    txt('heatInfo',live?'Выберите две точки истории для сравнения. Сначала откройте нужную ветку и шаг на графике.':
        'Сравнение недоступно. Для него нужны два последовательных читаемых состояния.');
    return
  }
  txt('heatName',left.branch+' · '+left.step+'  →  '+(left.branch===right.branch?'':right.branch+' · ')+right.step);
  txt('heatInfo','Изменилось '+num(report.changed)+' из '+num(report.parameters)+' весов. '+
    (live?'Для другой пары нажмите «Выбрать шаги».':'Показана пара на момент экспорта. В локальной сессии можно выбрать другие шаги.'));
  const fields=[...new Set(['w',...Object.values(report.tensors).flatMap(parts=>Object.keys(parts))])];
  const labels={w:'Веса',m:'Первый момент',v:'Второй момент',step:'Счётчик шагов',buf:'Импульс'};
  options('part',fields,fields.map(k=>labels[k]||k));
  $('layerFilter').value='';renderHeat()
}
function renderHeat(){
  const key=$('part').value,sort=$('sortHeat').value||'mean_abs',query=$('layerFilter').value.toLowerCase();
  let rows=[],mean=0,peak=0;
  for(const [name,tensor] of Object.entries(heatReport.tensors)){
    const v=tensor[key];
    if(!v)continue;
    mean=Math.max(mean,v.mean_abs||0);peak=Math.max(peak,v.max_abs||0);
    if(name.toLowerCase().includes(query))rows.push([name,v])
  }
  rows.sort((a,b)=>(b[1][sort]??-1)-(a[1][sort]??-1));
  const cell=(v,scale,s)=>{
    const t=scale&&Number.isFinite(v)?Math.min(1,v/scale):0;
    return '<td style="background:rgba(0,124,101,'+(.04+.96*t)+');color:'+(t>.85?'white':'#102434')+'">'+esc(s)+'</td>'
  };
  $('heat').innerHTML='<thead><tr><th>Тензор</th><th>Изменено / всего</th><th>Среднее |Δ|</th><th>Макс. |Δ|</th></tr></thead><tbody>'+
    rows.map(([name,v])=>'<tr><td>'+esc(name)+'</td>'+cell(v.changed,v.total,num(v.changed)+' / '+num(v.total))+
      cell(v.mean_abs,mean,num(v.mean_abs))+cell(v.max_abs,peak,num(v.max_abs))+'</tr>').join('')+
    (rows.length?'':'<tr><td colspan="4">Нет подходящих тензоров</td></tr>')+'</tbody>'
}
function events(){
  const count=data.events.length;
  $('eventData').hidden=!count;
  txt('incidentCount',num(count));$('incidentCount').className='pill '+(count?'warn':'muted');
  txt('eventHelp',count?'Перейдите к сохранённому шагу после реакции на инцидент.':'В этой истории нет записей защиты обучения.');
  if(!count)return;
  const reason={nonfinite_metric:'NaN или ∞ в метрике',nonfinite_gradient:'NaN или ∞ в градиенте',
    gradient_norm:'Высокая норма градиента',loss_spike:'Скачок ошибки',nonfinite_state:'NaN или ∞ в состоянии',
    plateau:'Нет прогресса',overfit:'Переобучение'};
  const total=Math.ceil(count/25);
  eventPage=Math.max(0,Math.min(total-1,eventPage));
  $('eventNav').hidden=total===1;$('newer').disabled=eventPage===0;$('older').disabled=eventPage===total-1;
  txt('page',(eventPage+1)+' / '+total);
  const end=count-25*eventPage;
  const recent=data.events.slice(Math.max(0,end-25),end).reverse();
  const values=a=>Array.isArray(a)?a.map(num).map(esc).join(' · '):'—';
  $('eventRows').innerHTML=recent.map((e,i)=>{
    const exists=data.branches.some(z=>z.name===e.branch&&z.steps.some(p=>p[0]===e.step));
    return '<tr><td>'+esc(e.source)+'</td><td>'+esc(e.attempted_step)+'</td><td>'+esc(reason[e.reason]||e.reason)+'</td><td>'+
      (e.action==='fork'?pill('Новая ветка','ok'):pill('Остановка','warn'))+'</td><td>'+values(e.learning_rates)+'</td><td>'+
      values(e.weight_decays)+'</td><td>'+(exists?'<button data-index="'+i+'" title="'+esc(e.branch)+'">Шаг '+esc(e.step)+'</button>':'—')+'</td></tr>'
  }).join('');
  $('eventRows').querySelectorAll('button').forEach(btn=>btn.onclick=()=>{const e=recent[btn.dataset.index];select(e.branch,e.step)})
}
$('newer').onclick=()=>{eventPage--;events()};$('older').onclick=()=>{eventPage++;events()};
$('part').onchange=renderHeat;$('sortHeat').onchange=renderHeat;$('layerFilter').oninput=renderHeat;
function compareAt(step,current){
  const b=data.branches[Number($('compare').value)];
  $('pairReadout').hidden=!b;
  if(!b)return;
  let lo=0,hi=b.steps.length-1;
  while(lo<hi){const m=Math.floor((lo+hi)/2);if(b.steps[m][0]<step)lo=m+1;else hi=m}
  const valueB=b.steps[lo][0]===step?value(b.steps[lo]):null;
  const format=metric==='size'?bytes:num;
  const diff=Number.isFinite(valueB)&&Number.isFinite(current)?current-valueB:null;
  txt('pairReadout','Шаг '+step+'   ·   '+active.name+'   '+format(current)+'   /   '+b.name+'   '+format(valueB)+
    (diff==null?'   ·   Нет пары на этом шаге':'   ·   Разница   '+(diff<0?'−':diff>0?'+':'')+format(Math.abs(diff))))
}
function dialog(title,html){
  txt('title',title);txt('problem','');$('body').innerHTML=html;$('modal').showModal()
}
const selected=()=>({branch:active.name,step:active.steps[position][0]});
$('branch').onchange=()=>select($('branch').value);
$('study').onchange=rank;$('filter').oninput=branches;
$('range').oninput=e=>move(+e.target.value);
$('number').onchange=e=>move(nearest(+e.target.value));
$('prev').onclick=()=>move(position-1);$('next').onclick=()=>move(position+1);
$('compare').onchange=()=>{draw();move(position)};
$('metric').onchange=e=>{metric=e.target.value;draw();move(position)};
$('chart').onpointerdown=locate;$('chart').onpointermove=e=>{if(e.buttons===1)locate(e)};
window.addEventListener('resize',()=>{draw();move(position)});
$('close').onclick=()=>$('modal').close();
$('restore').onclick=()=>{
  const s=selected();
  dialog('Восстановить шаг '+s.step,'<p>Для открытой истории с подключённым оптимизатором выполните в Python</p><pre id="code"></pre><small>Восстановление заменит текущие веса и сбросит накопленные градиенты. Для продолжения с промежуточного шага вызовите run.branch().</small>');
  txt('code','run.checkout('+JSON.stringify(s.branch)+')\nrun.restore(step='+s.step+')')
};
if(live){
  for(const id of ['reload','verify','fork','diff','export','recover'])$(id).hidden=false;
  async function refresh(verify,name=active.name,step){
    data=await post({op:'data',verify});load(name,step)
  }
  handle('reload',()=>refresh(false));handle('verify',()=>refresh(true,active.name,selected().step));
  handle('recover',()=>{
    const source=active.name;
    dialog('Проверить и восстановить ветку','<p>Replay проверит всю ветку «'+esc(source)+'». Если её конец повреждён, создаст новую ветку с последнего исправного шага. Исходная история и запущенная модель сохранятся.</p><div class="actions"><button id="confirm" class="primary">Проверить и продолжить</button></div>');
    handle('confirm',async()=>{
      const result=await post({op:'recover',branch:source});
      $('modal').close();await refresh(true,result.branch,result.step);
      notify(result.branch===source?'Последний шаг исправен':'Открыта '+result.branch+' с шага '+result.step)
    })
  });
  handle('fork',()=>{
    const s=selected();
    dialog('Новая ветка с шага '+s.step,'<label for="name">Название ветки</label><input id="name" placeholder="experiment-02"><div class="actions"><button class="primary" id="create">Создать и открыть</button></div>');
    handle('create',async()=>{
      const name=$('name').value.trim();if(!name)throw new Error('Введите название ветки');
      const result=await post({op:'fork',...s,name});$('modal').close();await refresh(false,result.branch);notify('Создана ветка '+result.branch)
    })
  });
  $('compareLayers').hidden=false;$('compareLayers').onclick=()=>$('diff').onclick();
  handle('diff',()=>{
    const s=selected();
    dialog('Сравнение с шагом '+s.step,'<label for="other">Ветка для сравнения</label><select id="other"></select><label for="target">Шаг</label><input type="number" id="target"><div class="actions"><button id="check" class="primary">Сравнить веса</button></div><div id="result"></div>');
    options('other',data.branches.map(b=>b.name));$('other').value=s.branch;
    $('target').value=active.steps[Math.max(0,position-1)][0];
    const comparison=data.branches[Number($('compare').value)];
    if(comparison){$('other').value=comparison.name;$('target').value=Math.min(end(comparison),s.step)}
    $('other').onchange=()=>{$('target').value=Math.min(s.step,end(data.branches[$('other').selectedIndex]))};
    handle('check',async()=>{
      txt('problem','');txt('result','');
      const other={branch:$('other').value,step:Number($('target').value)};
      if(!$('target').value||!Number.isSafeInteger(other.step)||other.step<0)throw new Error('Укажите целый номер шага');
      const report=await post({op:'diff',...s,other_branch:other.branch,other_step:other.step});
      showHeat(report,s,other);
      $('result').innerHTML='<h3 style="margin-top:16px">Изменилось '+num(report.changed)+' из '+num(report.parameters)+'</h3><div class="table"><table><tr><th>Тензор</th><th>Изменено</th><th>Макс. |Δ|</th></tr>'+
        Object.entries(report.tensors).map(([name,v])=>'<tr><td>'+esc(name)+'</td><td>'+num(v.w.changed)+'</td><td>'+num(v.w.max_abs)+'</td></tr>').join('')+'</table></div><div class="actions"><button id="toHeat">К тепловой карте слоёв</button></div>';
      $('toHeat').onclick=()=>{$('modal').close();$('layers').scrollIntoView({block:'start'})}
    })
  });
  handle('export',async()=>{
    const s=selected(),blob=await post({op:'export',...s}),a=document.createElement('a');
    a.href=URL.createObjectURL(blob);a.download='replay-step-'+s.step+'.npz';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),60000)
  })
}
load(data.active,data.cursor);
</script></body></html>"""
