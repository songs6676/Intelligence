import {update,configure} from './scene.js'
import {sample} from './motion.js'
import {prefs,key,editing,setup} from './settings.js'

const $=id=>document.getElementById(id)
const hasMate=(active,team)=>!active||active.includes(2*team+1)
const lineup=active=>(hasMate(active,0)?2:1)+' 对 '+(hasMate(active,1)?2:1)
const socket=new WebSocket('ws://'+location.host+'/match')
const held=new Set()
let state, live, config='', noticeTimer, pitch=0, catalog={}, tape=null, loading=0
let mouseX=0,mouseFrame=0
const requestedMode=new URLSearchParams(location.search).get('classroom')
const classroom=['dual','hide'].includes(requestedMode)
let third=classroom,pendingPolicy=''
if(classroom)socket.addEventListener('open',()=>send('mode',{value:requestedMode}),{once:true})
const textKeys=(...ids)=>ids.map(key).join(' ')
function clean(on){document.body.classList.toggle('clean',on)}
function send(op,extra={}){
  if(socket.readyState===1)socket.send(JSON.stringify({op,...extra}))
}
function notice(text,delay=1800){
  clearTimeout(noticeTimer)
  $('notice').hidden=false;$('notice').textContent=text
  if(delay)noticeTimer=setTimeout(()=>$('notice').hidden=true,delay)
}
function keys(toggle=''){
  const down=k=>held.has(k)
  const moves=(a,d,s,w,e,f,l,r)=>[down(d)-down(a),down(w)-down(s),down(e),toggle===f,2*(down(r)-down(l))]
  const row=p=>moves(...['Left','Right','Back','Forward','Grab','Lock','TurnL','TurnR'].map(k=>prefs.keys[p+k]))
  send('keys',{value:[row('p1'),row('p2')]})
}
function command(op,extra={}){
  // Fast-forward changes only the clock. Keep tracking held keys until
  // keyup, including keys released while the preparation phase is skipped.
  if(op==='skip'&&!tape)return send(op,extra)
  held.clear();pitch=0;mouseX=0
  if(op==='pause'||op==='reset')clean(false)
  if(document.pointerLockElement)document.exitPointerLock()
  if(tape){
    if(op==='mode'){
      tape.mode=extra.value
      if(tape.mode!=='watch')tape.compare=null
    }
    if(op==='switch'&&hasMate(tape.frames[0].active,extra.team))tape.slots[extra.team]^=1
    if(op==='reset')tape.i=0
    if(op==='pause')tape.running=false
    showFrame()
    return
  }
  if(op==='policy'&&extra.value){
    pendingPolicy=extra.value
    notice('正在加载对局策略…',0)
  }
  send(op,extra)
}
function play(){
  if(!state)return
  if(tape){
    if(tape.i>=tape.frames.length-1)tape.i=0
    tape.running=!tape.running;tape.last=performance.now();showFrame()
  }else command(state.running?'pause':'play')
}
window.addEventListener('keydown',e=>{
  if(editing()||e.metaKey||e.altKey||e.ctrlKey||!state)return
  if(e.code==='Escape'){
    if(document.body.classList.contains('clean'))return clean(false)
    if(state.running)command('pause')
    return
  }
  if(!Object.values(prefs.keys).includes(e.code))return
  if(e.target.tagName==='SELECT'||(e.target.tagName==='INPUT'&&e.code.startsWith('Arrow')))return
  e.preventDefault()
  if(e.repeat)return
  if(e.code===prefs.keys.pause)return play()
  if(e.code===prefs.keys.clean)return clean(!document.body.classList.contains('clean'))
  if(e.code===prefs.keys.reset)return command('reset')
  if(e.code===prefs.keys.pov)return toggleCamera()
  if(tape||state.mode==='watch'||state.t===state.end)return
  if(!state.running&&state.t<state.end)send('play')
  held.add(e.code);keys(e.code)
})
window.addEventListener('keyup',e=>{if(held.delete(e.code))keys()})
window.addEventListener('blur',()=>{
  held.clear()
  if(!tape)keys()
  if(state?.running)command('pause')
})
const arena=$('arena')
arena.addEventListener('click',async()=>{
  if(!state||state.mode==='watch'||tape||state.t===state.end)return
  if(!state.running)send('play')
  try{await arena.requestPointerLock()}catch{notice('可用 '+key('p1TurnL')+' / '+key('p1TurnR')+' 转头')}
})
document.addEventListener('mousemove',e=>{
  if(document.pointerLockElement!==arena||!state?.running||tape)return
  pitch=Math.max(-.85,Math.min(.7,pitch-e.movementY*.0035*prefs.sensitivity/100))
  mouseX+=e.movementX*.085*prefs.sensitivity/100
  if(!mouseFrame)mouseFrame=requestAnimationFrame(()=>{
    if(document.pointerLockElement===arena&&state?.running)send('turn',{value:mouseX,pitch})
    mouseFrame=mouseX=0
  })
})
document.addEventListener('pointerlockchange',()=>{
  if(!document.pointerLockElement&&live?.running&&!tape)command('pause')
})
$('hudPause').onclick=play
function toggleCamera(){
  if(!state||state.mode==='watch'||state.compare)return
  third=!third
  display(state)
}
$('hudPov').onclick=$('cameraSwitch').onclick=toggleCamera
$('hudSkip').onclick=()=>command('skip')
$('play').onclick=play
for(const op of ['reset','shuffle','skip','save'])$(op).onclick=()=>command(op)
$('mapKind').onchange=()=>{
  $('mapKind').blur()
  command('map',{value:$('mapKind').value})
}
document.querySelectorAll('[data-mode]').forEach(btn=>btn.onclick=()=>command('mode',{value:btn.dataset.mode}))
document.querySelectorAll('[data-god]').forEach(btn=>btn.onclick=()=>{if(!tape)send('vision',{value:btn.dataset.god==='1'})})

const opts=(select,entries)=>{
  select.replaceChildren(...entries.map(([key,title])=>new Option(title,key)))
}
async function refresh(){
  catalog=await (await fetch('/catalog')).json()
  const entries=Object.entries(catalog).sort(([,a],[,b])=>Number(!!b.recurrent)-Number(!!a.recurrent))
  const best=new Map()
  for(const [k,v] of entries){
    const m=v.run?.match(/^warp(Rooms)?(17|43)balanceLong(\d+)$/)
    if(!m||!v.playable||v.kind!=='eval')continue
    const id=(m[1]||'')+m[2]+v.variant
    if(!best.has(id)||best.get(id)[1].steps<v.steps)best.set(id,[k,v])
  }
  const latest=[...best.values()]
  opts($('opponent'),[['','脚本陪练'],...latest.map(([k,v])=>[k,(v.random_teams?'随机房间 · 随机人数':v.map_kind==='rooms'?'随机房间':'续训')+' · '+(v.variant==='local'?'局部':'全图')+' '+v.run.match(/\d+/)[0]+' · '+(v.steps/80).toLocaleString('en-US')+' 局']),
    ...entries.filter(([,v])=>v.playable&&v.kind==='live').map(([k,v])=>[k,v.title]),
    ...entries.filter(([k,v])=>v.playable&&v.kind==='eval'&&!latest.some(([id])=>id===k))
    .map(([k,v])=>[k,v.title.replace(' · 同图评测','')])])
  $('opponent').value=live?.stage||''
}
function filter(kind){
  const records=Object.entries(catalog).filter(([,v])=>v.kind===kind&&(kind!=='switch'||v.variant==='local')&&v.side!=='again')
    .sort(([,a],[,b])=>Number(!!b.recurrent)-Number(!!a.recurrent))
  if(!records.length){notice('该分类还没有回放');return false}
  $('filter').value=kind
  opts($('recordings'),records.map(([k,v])=>[k,v.title.replace(' · 同图评测','').replace(' · 训练实录','').replace(' · 固定对手','')]))
  return true
}
$('filter').onchange=()=>{
  $('filter').blur()
  if(filter($('filter').value))load($('recordings').value)
  else $('filter').value=catalog[tape.key].kind
}
function milestones(){
  const entry=catalog[tape.key]
  return Object.keys(catalog).filter(k=>{
    const v=catalog[k]
    return v.kind===entry.kind&&v.run===entry.run&&v.variant===entry.variant&&v.cut===entry.cut&&v.side===entry.side
  }).sort((a,b)=>catalog[a].steps-catalog[b].steps)
}
$('milestone').oninput=()=>{
  const item=catalog[tape.key]
  if(item.kind==='switch'){
    $('steps').textContent='房间 '+(item.fixed.first_map+Number($('milestone').value))
    return
  }
  const key=milestones()[+$('milestone').value]
  $('steps').textContent=catalog[key].steps.toLocaleString()+' 步'
}
$('milestone').onchange=()=>{
  const item=catalog[tape.key], i=Number($('milestone').value)
  if(item.kind==='switch')load(tape.key,true,item.fixed.first_map+i)
  else load(milestones()[i],true)
}
function showStage(){
  const item=catalog[tape.key]
  $('training').hidden=item.kind==='manual'
  if($('training').hidden)return
  const ids=milestones()
  $('milestone').max=ids.length-1
  $('milestone').value=ids.indexOf(tape.key)
  $('steps').textContent=item.steps.toLocaleString()+' 步'
  const first=catalog[ids[0]].steps
  $('firstStep').textContent=first?first.toLocaleString()+' 步':'随机初始化'
  $('lastStep').textContent=catalog[ids.at(-1)].steps.toLocaleString()+' 步'
  const switching=item.kind==='switch'
  $('training').querySelector('h2').textContent=switching?'同一模型 · 换地图':'训练进度'
  $('milestone').setAttribute('aria-label',switching?'选择评测地图':'选择训练步数')
  if(item.kind==='branch'){
    const cut=item.cut
    const sec=(cut/tape.frames[0].hz).toFixed(1)
    $('training').querySelector('h2').textContent='原对局训练进度'
    $('metrics').innerHTML='<p>两边从第 '+cut+' 步（'+sec+' 秒）分开。此前为同一段实录。</p>'+
      '<div class="row"><span>原对局权重</span><b>'+item.steps.toLocaleString()+' 步</b></div>'+
      '<div class="row"><span>重试权重</span><b>'+item.updated.toLocaleString()+' 步</b></div>'+
      '<p>重试沿用物理状态和剩余时间。双方策略均已更新，动作也重新抽样。</p>'+
      '<button id="returnCut">回到重试点</button>'
    $('returnCut').onclick=()=>{tape.i=cut;tape.running=false;showFrame()}
    return
  }
  if(switching){
    const {first_map,maps}=item.fixed
    $('milestone').max=maps-1
    $('milestone').value=tape.room-first_map
    $('steps').textContent='房间 '+tape.room
    $('firstStep').textContent=first_map
    $('lastStep').textContent=first_map+maps-1
  }
  const m=item.metrics
  const other=tape.compare&&catalog[counterpart()]?.metrics
  const fmt=x=>(x*100).toFixed(1)+'%'
  if(item.kind==='train'&&item.batch){
    const {layouts,matchups}=item.batch
    const n=Object.values(matchups).reduce((a,b)=>a+b,0)
    const sizes=Object.entries(matchups).sort().map(([kind,count])=>
      '<div class="row"><span>'+kind.replace('v',' 对 ')+'</span><b>'+count+' 局</b></div>').join('')
    $('metrics').innerHTML='<h2>本批 '+n.toLocaleString()+' 局 · '+layouts+' 种布局</h2>'+sizes+
      '<p>本局蓝方在前，红方在后。两种视野共用地图、人数和出生位置。</p>'
    return
  }
  if(item.kind==='fixed'||switching){
    const f=item.fixed,g=tape.compare&&catalog[counterpart()]?.fixed
    if(!f||tape.compare&&!g){
      $('metrics').textContent='正在汇总评测，完成后请重新打开回放。'
      return
    }
    const label=item.variant==='local'?'局部':'上帝'
    const line=(name,a,b)=>'<span>'+name+'</span>'+(g?'<b>'+a+'</b>':'<b></b>')+'<b>'+(g?b:a)+'</b>'
    const metric=(name,id,fmtValue=fmt)=>line(name,fmtValue(f[id]),g?fmtValue(g[id]):'')
    $('metrics').innerHTML='<div class="benchmark">'+line('脚本对手 · '+f.maps+' 图',label,label==='局部'?'上帝':'局部')+
      metric('准确率','accuracy')+metric('多数类基线','majority')+
      metric('暴露精确率','precision')+metric('暴露召回率','recall')+
      metric('Macro-F1','macro_f1',v=>v.toFixed(3))+
      metric('躲藏时间占比','hidden')+metric('蓝方胜率','win')+'</div>'+
      (switching?'<p>固定蓝方权重和脚本对手，只改变蓝方视野。上表为全部地图的平均表现。</p>':'')
    return
  }
  if(m&&other){
    const f=item.fixed, g=catalog[counterpart()].fixed
    const labels= item.variant==='local'?['局部','上帝']:['上帝','局部']
    const line=(k,x,y)=>'<span>'+k+'</span><b>'+x+'</b><b>'+y+'</b>'
    $('metrics').innerHTML='<div class="benchmark">'+line('自博弈 · 4 图',...labels)+
      line('准确率',fmt(m.accuracy),fmt(other.accuracy))+
      line('多数类基线',fmt(m.always_majority),fmt(other.always_majority))+
      line('暴露召回率',fmt(m.recall),fmt(other.recall))+
      line('Macro-F1',m.macro_f1.toFixed(3),other.macro_f1.toFixed(3))+
      (f&&g?'<b class="test">脚本寻找者 · '+f.maps+' 张新图</b>'+
      line('躲藏时间占比',fmt(f.hidden),fmt(g.hidden))+
      line('Macro-F1',f.macro_f1.toFixed(3),g.macro_f1.toFixed(3)):'')+'</div>'
    return
  }
  $('metrics').innerHTML=m?'<h2>暴露预测 · '+m.maps.length+' 张评测地图</h2>'+
    '<div class="row"><span>准确率</span><b>'+fmt(m.accuracy)+'</b></div>'+
    '<div class="row"><span>多数类基线</span><b>'+fmt(m.always_majority)+'</b></div>'+
    '<div class="row"><span>Macro-F1</span><b>'+m.macro_f1.toFixed(3)+'</b></div>':
    (item.random_teams?'<p>训练实录。每批随机分配地图和人数，两组视野使用相同开局。</p>':
      '<p>这段记录来自训练中的实际对局。不同阶段的地图会变化。</p>')
}
$('opponent').onchange=()=>{
  $('opponent').blur()
  command('policy',{value:$('opponent').value})
}
function counterpart(){
  const entry=catalog[tape.key]
  if(entry.kind==='branch')return entry.pair
  if(!['eval','fixed','switch'].includes(entry.kind)&&!(entry.kind==='train'&&entry.random_teams))return
  return Object.keys(catalog).find(k=>catalog[k].kind===entry.kind&&catalog[k].run===entry.run&&
    catalog[k].trained_as===entry.trained_as&&catalog[k].steps===entry.steps&&catalog[k].variant!==entry.variant)
}
async function fetchFrames(k,room){
  const r=await fetch('/replays/'+encodeURIComponent(k)+(room===undefined?'':'/'+room))
  if(!r.ok)throw Error('not found')
  return (await r.json()).frames
}
async function load(key,preserve=false,room){
  const seq=++loading
  const previous=tape
  if(tape)tape.running=false
  const item=catalog[key]
  if(item.kind==='switch')room??=item.fixed.first_map
  const frames=await fetchFrames(key,room)
  if(seq!==loading)return
  tape={key,room,frames,i:0,running:false,mode:'watch',slots:[0,2],compare:null}
  if(preserve){
    tape.i=Math.min(previous.i,frames.length-1)
    tape.mode=previous.mode
    tape.slots=previous.slots.map((id,team)=>hasMate(frames[0].active,team)?id:team*2)
  }
  if(item.kind==='branch'&&!preserve)tape.i=item.cut
  if((preserve?previous.compare:['switch','branch'].includes(item.kind))&&counterpart()){
    tape.compare=await fetchFrames(counterpart(),room)
    if(seq!==loading)return
  }
  $('recordings').value=key
  $('recordings').dataset.loaded=key
  $('tape').hidden=false
  $('scrub').max=frames.length-1
  $('challenge').hidden=!item.playable||item.kind==='fixed'
  $('compare').hidden=!counterpart()
  showStage()
  $('notice').hidden=true
  showFrame()
}
$('history').onclick=async()=>{
  if(tape)return exitTape()
  command('pause')
  await refresh()
  const saved=live?.saved
  if(!filter(saved?'manual':'eval')&&!filter('manual'))return
  const key=saved||$('recordings').value
  if(!key)return notice('暂无回放，完成一局或中途保存即可查看')
  await load(key)
}
$('recordings').onchange=()=>{ $('recordings').blur();load($('recordings').value) }
$('scrub').oninput=()=>{tape.i=+$('scrub').value;tape.running=false;showFrame()}
$('speed').onchange=()=>$('speed').blur()
$('compare').onclick=async()=>{
  const current=tape
  if(current.compare)current.compare=null
  else{
    const second=await fetchFrames(counterpart(),current.room)
    if(tape!==current)return
    current.compare=second
    current.mode='watch'
  }
  showStage()
  showFrame()
}
function exitTape(){
  ++loading
  tape=null
  $('tape').hidden=true
  $('training').hidden=true
  $('notice').hidden=true
  if(live)display(live)
}
$('exit').onclick=exitTape
$('challenge').onclick=()=>{
  const key=tape.key
  exitTape()
  command('policy',{value:key,matchMap:true})
}
function showFrame(){
  const i=Math.floor(tape.i)
  const f=sample(tape.frames,tape.i)
  const other=tape.compare&&sample(tape.compare,tape.i)
  $('scrub').value=i
  $('cursor').textContent=(tape.i/f.hz).toFixed(1)+' / '+((tape.frames.length-1)/f.hz).toFixed(1)+' s'
  $('compare').textContent=other?'单场':'并排对比'
  display({...f,mode:tape.mode,slots:tape.slots,running:tape.running,compare:other})
}
function tick(now){
  requestAnimationFrame(tick)
  if(!tape?.running)return
  tape.i=Math.min(tape.frames.length-1,tape.i+Math.max(0,now-tape.last)*tape.frames[0].hz*Number($('speed').value)/1000)
  tape.last=now
  if(tape.i>=tape.frames.length-1)tape.running=false
  showFrame()
}
requestAnimationFrame(tick)

function controls({mode,slots,god,stage,compare,active,map_kind='quadrant',random_teams}){
  const signature=JSON.stringify([mode,slots,god,stage,tape?.key,!!compare,third,active,map_kind,random_teams])
  if(config===signature)return
  config=signature
  const dual=mode==='dual',watch=mode==='watch',hide=mode==='hide'
  document.body.classList.toggle('fps',!watch)
  document.body.classList.toggle('split',dual||!!compare)
  document.body.classList.toggle('comparing',!!compare)
  document.body.classList.toggle('replaying',!!tape)
  $('shuffle').disabled=!!tape
  $('mapSource').hidden=!!tape
  $('mapKind').value=random_teams?'mixed':map_kind
  $('source').hidden=!!tape||(dual&&active?.length===2)
  $('opponent').value=stage||''
  for(const el of document.querySelectorAll('[data-mode]')){
    el.classList.toggle('on',el.dataset.mode===mode)
    el.setAttribute('aria-pressed',el.dataset.mode===mode)
  }
  for(const el of document.querySelectorAll('[data-god]')){
    el.disabled=!!tape
    el.classList.toggle('on',el.dataset.god===String(+god))
    el.setAttribute('aria-pressed',el.dataset.god===String(+god))
  }
  $('visionHint').textContent=compare?(catalog[tape.key].kind==='branch'?'同一局面，更新策略后再试一次。':'两组使用相同的初始地图和训练步数。'):(god?'蓝方额外拥有全局地图。':'蓝方仅看到前方 135° 内无遮挡的目标。')+'红方始终是局部视野。'
  const camera=third?'第三人称':'第一人称',target=third?'第一人称':'第三人称'
  $('pov').textContent=(tape?'回放 · ':'')+(compare?'两组对比':watch?'全场观战':(dual?'双人分屏':hide?'躲藏者':'寻找者')+' · '+camera)
  $('cameraSwitch').hidden=$('hudPov').hidden=watch||!!compare
  $('cameraSwitch').innerHTML='<span>'+camera+'　→　切换到'+target+'</span><kbd>'+key('pov')+'</kbd>'
  $('hudPov').textContent=key('pov')+' · 切到'+target
  $('bot').textContent=lineup(active)+' · '+(tape?(catalog[tape.key]?.recurrent?'训练回放 · 6 秒':'对局回放'):
    (dual&&active?.length===2?'双人':stage?'神经网络':'脚本陪练')+' · 30 秒')
  const row=(label,ks)=>'<div class="keyline">'+label+'<div>'+ks.split(' ').map(k=>'<kbd>'+k+'</kbd>').join('')+'</div></div>'
  const slot=team=>'<div class="slot"><span><i class="face '+(team?'red':'blue')+'"></i>P'+(dual&&team?2:1)+'　'+(team?'寻找者':'躲藏者')+(!hasMate(active,team)?'</span>':' '+(slots[team]%2+1)+' 号</span><button data-switch="'+team+'">切换队员 ⇄</button>')+'</div>'
  const slotsHtml=watch?'':dual?slot(0)+slot(1):slot(hide?0:1)
  $('controls').innerHTML=slotsHtml+(tape?row('播放 / 暂停',key('pause'))+'<div class="rule">拖动进度条回看，点上方角色切换镜头。</div>':watch?
    row('开始 / 暂停',key('pause'))+row('同图重开',key('reset'))+row('纯画面',key('clean'))+'<div class="rule">点上方的角色，随时接管对局。</div>':
    dual?row('P1　移动 · 抓 · 锁',textKeys('p1Forward','p1Left','p1Back','p1Right','p1Grab','p1Lock'))+row('P2　移动 · 抓 · 锁',textKeys('p2Forward','p2Left','p2Back','p2Right','p2Grab','p2Lock'))+
      '<div class="rule">转头　P1 鼠标或 '+textKeys('p1TurnL','p1TurnR')+'　 P2 '+textKeys('p2TurnL','p2TurnR')+'</div>':
    row('移动 · 侧移',textKeys('p1Forward','p1Left','p1Back','p1Right'))+row('鼠标或按键转头',textKeys('p1TurnL','p1TurnR'))+row('按住抓取 · 锁箱',textKeys('p1Grab','p1Lock')))
  for(const el of document.querySelectorAll('[data-switch]'))el.onclick=()=>command('switch',{team:+el.dataset.switch})
}
function panels(s){
  if(s.mode==='watch'&&!s.compare)return
  for(const [j,name] of ['left','right'].entries()){
    const pane=$(name)
    const id=s.mode==='seek'?s.slots[1]:s.slots[j]
    const f=j?s.compare:s
    const label=s.compare?(catalog[tape.key].kind==='branch'?(j?'中途重试':'原对局'):(f.god?'上帝视角':'局部视野')+' · '+lineup(f.active)):'P'+(j+1)+' · '+(id<2?'躲藏者':'寻找者')+(hasMate(s.active,id>>1)?' '+(id%2+1):'')
    const tag=pane.querySelector('span')
    if(tag.textContent!==label)tag.textContent=label
    pane.classList.toggle('red',s.compare?!!j:id>=2)
    const hint=s.compare?'躲藏 '+(f.hidden/f.hz).toFixed(1)+' s':s.grip[id]>=0?'抓取中':id>=2&&s.t<s.prep?'等待蓝方准备':!j&&!tape&&document.pointerLockElement!==arena?'点击画面控制鼠标 · Esc 暂停':''
    const info=pane.querySelector('b')
    if(info.textContent!==hint)info.textContent=hint
  }
}
function setText(id,text){
  if($(id).textContent!==text)$(id).textContent=text
}
function display(s){
  const prev=state
  state=s
  const {t,prep,end,hz,mode,hidden,exposed,running}=s
  if(!tape&&pendingPolicy&&s.stage===pendingPolicy){
    pendingPolicy=''
    notice('已加载对局策略')
  }
  setText('chaseRule','追逐 '+Number(((end-prep)/hz).toFixed(2))+' 秒，累计时间更长的一队获胜。')
  const finished=t===end,preparing=t<prep,waiting=mode==='seek'||mode==='dual'
  if(!prev){
    $('notice').hidden=true
    $('play').disabled=false
  }
  document.body.classList.toggle('immersive',!tape&&running&&mode!=='watch')
  controls(s)
  if(tape&&!!prev?.compare!==!!s.compare)showStage()
  panels(s)
  $('save').hidden=!!tape||!t||running||finished
  if(!tape&&s.saved&&s.saved!==prev?.saved)notice('回放已保存')
  if(finished&&document.pointerLockElement)document.exitPointerLock()
  setText('room',(s.map_kind==='rooms'?'随机地图 ':'房间 ')+String(s.seed).padStart(3,'0')+(s.rooms?' · '+s.rooms+' 间':'')+' · '+lineup(s.active))
  const win=hidden===exposed?'平局':hidden>exposed?'蓝方获胜':'红方获胜'
  setText('status',finished?win:!running&&t?'已暂停':preparing?'准备阶段':'追逐阶段')
  setText('hint',finished?'本局已结束':preparing?(waiting?'红方等待，蓝方可移动':'蓝方先行动，红方等待'):(s.found?'红方发现了目标':s.active?'蓝方未被发现':'两名躲藏者都未被发现'))
  if(s.compare)setText('hint','左场计时 · '+(s.god?'上帝视角':'局部视野'))
  if(tape&&catalog[tape.key]?.kind==='branch'){
    const k=catalog[tape.key].cut
    setText('hint',t<k?'共同实录':t===k?'第 '+k+' 步 · 重试起点':'左场计时 · 重试后 '+(t-k)+' 步')
  }
  const left=(preparing?prep:end)-t
  setText('time','00:'+String(Math.ceil(left/hz)).padStart(2,'0'))
  setText('hudTime',(preparing?'准备 ':'追逐 ')+$('time').textContent)
  $('hudSkip').hidden=!preparing||s.fast
  $('progress').style.width=(100*left/(preparing?prep:end-prep))+'%'
  $('progress').style.background=preparing?'#28a580':s.found?'#f35a3d':'#2679e2'
  for(const id of ['hidden','exposed'])$(id).firstChild.nodeValue=(s[id]/hz).toFixed(1)
  $('skip').hidden=!!tape||!preparing||s.fast||(!waiting&&!running)
  $('playIcon').setAttribute('href',running?'#pause':'#triangle')
  setText('playText',tape?(running?'暂停回放':'播放回放'):running?'暂停':finished?'再来一局':t?'继续':'开始对局')
  if(!tape&&prev&&t===0&&prev.t>0)$('notice').hidden=true
  if(!tape&&prev&&prev.t<prep&&!preparing)notice('开始寻找！')
  if(!tape&&prev&&prev.t!==end&&finished)notice(win+'　·　按'+key('pause')+'再玩一局',0)
  if(!tape&&prev&&t>0&&t<end&&s.locks.some((v,i)=>v!==prev.locks[i])){
    const id=s.locks.findIndex((v,i)=>v!==prev.locks[i])
    notice(s.locks[id]?'箱子已锁定':'已解锁',950)
  }
  update({...s,third,pitch:tape?(s.pitch||0):pitch},!!tape)
}
socket.onmessage=e=>{live=JSON.parse(e.data);if(!tape)display(live)}
socket.onclose=()=>{notice('连接已断开，请重新启动游戏并刷新页面',0);$('play').disabled=true}
setup(()=>{
  if(state?.running)command('pause')
  held.clear()
},()=>{
  config=''
  document.querySelector('#play kbd').textContent=key('pause')
  $('reset').title='同一布局重新开始 ('+key('reset')+')'
  configure(prefs)
  if(state)controls(state)
},notice)
refresh()
