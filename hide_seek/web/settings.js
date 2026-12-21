const $=id=>document.getElementById(id)
const defaults={
  p1Forward:'KeyW',p1Left:'KeyA',p1Back:'KeyS',p1Right:'KeyD',
  p1TurnL:'KeyZ',p1TurnR:'KeyX',p1Grab:'KeyE',p1Lock:'KeyF',
  p2Forward:'ArrowUp',p2Left:'KeyJ',p2Back:'ArrowDown',p2Right:'KeyL',
  p2TurnL:'ArrowLeft',p2TurnR:'ArrowRight',p2Grab:'KeyK',p2Lock:'KeyI',
  pause:'Space',reset:'KeyR',clean:'KeyH',pov:'KeyV'
}
const moves={Forward:'前进',Back:'后退',Left:'左移',Right:'右移',TurnL:'左转',TurnR:'右转',Grab:'抓住物体',Lock:'锁定 / 解锁'}
const shared={pause:'播放 / 暂停',reset:'同图重开',clean:'纯画面',pov:'第一 / 第三人称'}
const names={Space:'空格',ArrowLeft:'←',ArrowRight:'→',ArrowUp:'↑',ArrowDown:'↓',ShiftLeft:'左 Shift',ShiftRight:'右 Shift'}
const label=k=>names[k]||k.replace(/^(Key|Digit)/,'').replace('Numpad','小键盘 ')
const allowed=c=>typeof c==='string'&&(Object.hasOwn(names,c)||/^(Key[A-Z]|Digit[0-9]|Numpad[0-9])$/.test(c))
const storageKey='hide-seek.controls.v1'
const initial=()=>({keys:{...defaults},sensitivity:100,fov:0,quality:'normal',meter:false})
function read(){
  const s=initial()
  try{
    const data=JSON.parse(localStorage.getItem(storageKey))
    if(!data)return s
    // Migrate saved layouts even when someone already uses V for movement.
    if(data.keys&&!data.keys.pov)data.keys.pov=[...'VCBNMABCDEFGHIJKLMNOPQRSTUVWXYZ'].map(x=>'Key'+x).find(x=>!Object.values(data.keys).includes(x))
    const entries=Object.keys(defaults).map(k=>[k,data.keys?.[k]])
    if(entries.every(([,v])=>allowed(v))&&new Set(entries.map(([,v])=>v)).size===entries.length)s.keys=Object.fromEntries(entries)
    if(['fast','normal','high'].includes(data.quality))s.quality=data.quality
    if(Number.isInteger(data.sensitivity)&&data.sensitivity>=25&&data.sensitivity<=250)s.sensitivity=data.sensitivity
    if(Number.isInteger(data.fov)&&data.fov>=55&&data.fov<=105)s.fov=data.fov
    s.meter=data.meter===true
  }catch{}
  return s
}
export const prefs=read()
export const key=id=>label(prefs.keys[id])
export const editing=()=>$('prefs').open
export function setup(open,apply,notice){
  let draft,active
  const tip='点选按键后按下新键，Esc 取消改键。'
  const titles={}
  function binding(id,name){
    titles[id]=name
    return '<button data-key="'+id+'" aria-label="'+name+'"></button>'
  }
  $('bindings').innerHTML='<b>操作</b><b>P1</b><b>P2</b>'+Object.entries(moves).map(([id,name])=>
    '<span>'+name+'</span>'+binding('p1'+id,'P1 '+name)+binding('p2'+id,'P2 '+name)).join('')
  $('shortcuts').innerHTML=Object.entries(shared).map(([id,name])=>'<span>'+name+'</span>'+binding(id,name)).join('')
  const buttons=[...document.querySelectorAll('[data-key]')]
  function listen(id=null){
    active=id
    for(const b of buttons){
      const k=b.dataset.key
      b.textContent=k===active?'请按键':label(draft.keys[k])
      b.classList.toggle('active',k===active)
    }
    $('keyTip').textContent=active?'支持字母、数字、方向键、Shift 和空格。':tip
    $('cleanTip').textContent='按 '+label(draft.keys.clean)+' 切换纯画面，Esc 返回。'
  }
  for(const b of buttons)b.onclick=()=>listen(active===b.dataset.key?null:b.dataset.key)
  function show(data){
    draft=data
    $('quality').value=data.quality
    $('meter').checked=data.meter
    $('sensitivity').value=data.sensitivity
    $('fov').value=data.fov||54
    $('sensitivityValue').textContent=data.sensitivity+'%'
    $('fovValue').textContent=data.fov?data.fov+'°':'自动'
    listen()
  }
  for(const id of ['quality','sensitivity','fov','meter'])$(id).oninput=()=>{
    draft.quality=$('quality').value
    draft.meter=$('meter').checked
    draft.sensitivity=+$('sensitivity').value
    draft.fov=+$('fov').value===54?0:+$('fov').value
    show(draft)
  }
  document.addEventListener('keydown',e=>{
    if(!editing()||!active||e.code==='Tab')return
    e.stopPropagation();e.preventDefault()
    if(e.repeat)return
    if(e.code==='Escape')return listen()
    if(!allowed(e.code)||e.ctrlKey||e.altKey||e.metaKey){
      $('keyTip').textContent='不支持此键，请换一个按键。';return
    }
    const used=Object.keys(draft.keys).find(k=>draft.keys[k]===e.code&&k!==active)
    if(used){
      $('keyTip').textContent=label(e.code)+' 已用于「'+titles[used]+'」，请换一个。'
      return
    }
    draft.keys[active]=e.code
    listen()
  },true)
  $('settings').onclick=()=>{
    open()
    show(structuredClone(prefs))
    $('prefs').showModal()
  }
  $('cancel').onclick=()=>$('prefs').close()
  $('defaults').onclick=()=>show(initial())
  $('apply').onclick=()=>{
    Object.assign(prefs,draft)
    $('prefs').close()
    apply()
    try{localStorage.setItem(storageKey,JSON.stringify(prefs))}
    catch{notice('浏览器未允许保存，设置仅本次生效')}
  }
  $('fullscreen').onclick=async()=>{
    try{
      if(document.fullscreenElement)await document.exitFullscreen()
      else await document.documentElement.requestFullscreen()
    }catch{ $('keyTip').textContent='浏览器未允许全屏，可尝试 F11。' }
  }
  document.addEventListener('fullscreenchange',()=>{
    $('fullscreen').textContent=document.fullscreenElement?'退出全屏':'进入全屏'
  })
  apply()
}
