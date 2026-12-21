import {LiveMotion} from './motion.js'
import * as T from 'three'
import {RoundedBoxGeometry} from '/RoundedBoxGeometry.js'

const canvas = document.querySelector('#arena')
const renderer = new T.WebGLRenderer({canvas, antialias:true, alpha:true, powerPreference:'high-performance'})
renderer.setPixelRatio(Math.min(devicePixelRatio, 1.6))
renderer.shadowMap.enabled = true
renderer.shadowMap.type = T.PCFSoftShadowMap
const scene = new T.Scene()
const camera = new T.OrthographicCamera(-4,4,4,-4,.1,60)
const sun = new T.DirectionalLight(0xfff4d9, 2.05)
sun.position.set(-3.2,7,3.5)
sun.castShadow = true
Object.assign(sun.shadow.camera, {left:-5, right:5, top:5, bottom:-5, near:.5, far:20})
sun.shadow.mapSize.set(1536,1536)
sun.shadow.bias = -.00022
sun.shadow.normalBias = .009
scene.add(sun, new T.HemisphereLight(0xfffefa,0xe3e9fc,1.83))
const stage = new T.Group()
scene.add(stage)
const blue = 0x2473ed, red = 0xfa4b26
const mats = new Map(), shapes = new Map()
function solid(color){
  if(!mats.has(color)) mats.set(color, new T.MeshStandardMaterial({color,roughness:.74}))
  return mats.get(color)
}
function mesh(group, geo, material, x,y,z, shadow=true){
  const obj = new T.Mesh(geo,typeof material==='number'?solid(material):material)
  obj.position.set(x,y,z)
  obj.castShadow = shadow
  obj.receiveShadow = true
  group.add(obj)
  return obj
}
function box(g,c,w,h,d,x,y,z,r=.012){
  // Reuse common meshes for planks, tiles and fittings.
  const key = [w,h,d,r].join()
  if(!shapes.has(key)) shapes.set(key, r ? new RoundedBoxGeometry(w,h,d,2,r) : new T.BoxGeometry(w,h,d))
  return mesh(g, shapes.get(key), c, x,y,z)
}
const sphere = new T.SphereGeometry(1,24,16)
function ball(g,c,x,y,z,rx,ry=rx,rz=rx){
  const b=mesh(g,sphere,c,x,y,z)
  b.scale.set(rx,ry,rz)
  return b
}
function texture(paint, size=256){
  const el=document.createElement('canvas')
  el.width=el.height=size
  paint(el.getContext('2d'),size)
  const tex=new T.CanvasTexture(el)
  tex.colorSpace=T.SRGBColorSpace
  tex.anisotropy=4
  return tex
}
const shade = texture((ctx,n)=>{
  const gr=ctx.createRadialGradient(n/2,n/2,0,n/2,n/2,n/2)
  gr.addColorStop(0,'rgba(18,40,31,.5)')
  gr.addColorStop(.5,'rgba(18,40,31,.26)')
  gr.addColorStop(1,'rgba(18,40,31,0)')
  ctx.fillStyle=gr;ctx.fillRect(0,0,n,n)
})
const plane = new T.PlaneGeometry()
function contact(group,x,y,z,w,d,alpha=.87){
  const mat = new T.MeshBasicMaterial({transparent:true,map:shade,opacity:alpha,depthWrite:false})
  const shadow=mesh(group,plane,mat,x,y,z,false)
  shadow.scale.set(w,d,1)
  shadow.rotation.x=-Math.PI/2
  return shadow
}
// Tabletop. All markings are paint, with no effect on collisions or sensing.
const tableShadow = texture((ctx,n)=>{
  ctx.filter='blur(16px)'
  ctx.fillStyle='#18372e'
  ctx.fillRect(40,40,n-80,n-80)
},512)
const floorShadow=mesh(scene,plane,new T.MeshBasicMaterial({map:tableShadow,transparent:true,opacity:.32,depthWrite:false}),.08,-.27,-.05,false)
floorShadow.rotation.x=-Math.PI/2
floorShadow.scale.set(7.55,7.55,1)
box(stage,0x345952,6.23,.21,6.23,0,-.145,0,.095)
box(stage,0x5d847b,6.24,.12,6.24,0,-.061,0,.055)
const court=texture((c,n)=>{
  c.fillStyle='#ded9bc';c.fillRect(0,0,n,n)
  c.strokeStyle='#cbc4aa';c.lineWidth=2
  for(let i=1;i<12;i++){
    c.beginPath();c.moveTo(n*i/12,0);c.lineTo(n*i/12,n);c.moveTo(0,n*i/12);c.lineTo(n,n*i/12);c.stroke()
  }
  c.strokeStyle='#f9f5db';c.lineWidth=5
  c.beginPath();c.roundRect(73,73,n-146,n-146,24);c.stroke()
  for(let i=1;i<12;i++)for(let j=1;j<12;j++){
    c.fillStyle='#afab96'
    c.fillRect(n*i/12-4,n*j/12-4,8,8)
  }
},1536)
const tile=mesh(stage,plane,new T.MeshStandardMaterial({map:court,roughness:.96}),0,.002,0,false)
tile.rotation.x=-Math.PI/2;tile.scale.set(6,6,1)
for(let i=0;i<4;i++){
  const side=new T.Group()
  side.rotation.y=Math.PI/2*i
  stage.add(side)
  box(side,0x53796f,5.96,.145,.165,0,.064,2.938,.035)
  box(side,0x90aa96,5.84,.03,.137,0,.137,2.938,.014)
  box(side,0x326158,.26,.21,.26,2.937,.083,2.937,.045)
  box(side,0xe7efd8,.125,.019,.125,2.937,.189,2.937,.009)
  for(const s of [-1,1]){
    box(side,0x38635b,.26,.18,.185,s*1.57,.073,2.94,.022)
    box(side,0xeff1d8,.14,.008,.035,s*1.57,.165,2.94,.003)
  }
}
const walls=new T.Group()
stage.add(walls)
function buildWalls(parts){
  walls.clear()
  for(const [x,y,w,d] of parts){
    const side=new T.Group(), length=2*Math.max(w,d)
    side.rotation.y=d>w ? Math.PI/2 : 0
    side.position.set(x-3,0,3-y)
    walls.add(side)
    box(side,0x38665f,length,.48,.113,0,.24,0,.015)
    box(side,0x789b89,length+.006,.042,.131,0,.491,0,.018)
    box(side,0x244d47,length,.075,.127,0,.046,0,.01)
    if(length>.22) for(const s of [-1,1]){
      box(side,0x2c534c,.052,.48,.128,s*(length/2-.028),.24,0)
      box(side,0xf2d990,.05,.015,.11,s*(length/2-.048),.515,0,.005)
    }
  }
}
function robot(g,i){
  const c=i<2?blue:red, dark=i<2?0x104ca3:0xbc321d, white=0xfffdf5
  const body=new T.Group()
  g.add(body)
  const feet=[]
  for(const s of [-1,1]){
    feet.push(ball(g,dark,s*.074,-.115,.026,.062,.045,.084))
    ball(body,c,s*.153,-.033,.038,.054,.068,.059)
  }
  ball(body,c,0,.016,0,.175,.176,.16)
  // The visor tilts upwards slightly so the eyes read from the overhead camera.
  const face=new T.Group()
  face.rotation.x=-.46
  body.add(face)
  ball(face,0x162d39,0,.004,.105,.145,.096,.085)
  for(const s of [-1,1]){
    ball(face,white,.061*s,.005,.17,.039,.054,.025)
    ball(face,0x1a2c35,.058*s,.006,.192,.018,.029,.009)
    ball(face,white,.058*s-.006,.02,.2,.006)
  }
  if(i%2===0){
    box(body,dark,.025,.094,.025,0,.189,-.035)
    ball(body,c,0,.245,-.035,.047)
    ball(body,white,-.012,.26,-.006,.013)
  }else{
    for(const s of [-1,1])ball(body,dark,s*.107,.141,-.031,.055,.064,.038)
  }
  return {body,feet}
}
function crate(g){
  const oak=0xc7833d, beam=0xf7bd64
  box(g,oak,.465,.465,.465,0,0,0,.022)
  for(let i=0;i<5;i++){
    const f=new T.Group()
    if(i===4) f.rotation.x=-Math.PI/2
    else f.rotation.y=i*Math.PI/2
    g.add(f)
    for(const s of [-1,1]){
      box(f,beam,.49,.064,.036,0,.211*s,.232,.008)
      box(f,beam,.062,.36,.036,.211*s,0,.232,.007)
    }
    box(f,0xf1ab51,.46,.061,.027,0,0,.236,.006).rotation.z=.7854
  }
  const latch=new T.Group()
  g.add(latch)
  box(latch,blue,.32,.05,.29,0,.264,0,.02)
  box(latch,0xfffef4,.15,.014,.105,0,.299,.033)
  const handle=mesh(latch,new T.TorusGeometry(.05,.013,8,20),0xfffef4,0,.30,-.016)
  handle.rotation.x=Math.PI/2
  latch.visible=false
  return latch
}
function wedge(g){
  const shape=new T.Shape()
  shape.moveTo(-.25,-.25);shape.lineTo(.25,-.25);shape.lineTo(-.25,.25);shape.closePath()
  const geo=new T.ExtrudeGeometry(shape,{depth:.49,bevelEnabled:false})
  const ramp=mesh(g,geo,0xf1a622,-.245,0,0)
  ramp.rotation.y=Math.PI/2
  for(let i=-2;i<=2;i++)
    box(g,0xffdf79,.44,.014,.035,0,.008+i*.094,i*.094,.005).rotation.x=-Math.PI/4
  for(const s of [-1,1])
    box(g,0x99511e,.031,.03,.68,.23*s,.006,0,.008).rotation.x=-Math.PI/4
  // Stamped incline markers on the high end.
  for(const s of [-1,1])box(g,0xffedb0,.175,.04,.012,s*.066,.012,.252).rotation.z=s*.55
}
function cone(i){
  const geometry=new T.BufferGeometry(), coords=new T.BufferAttribute(new Float32Array(54*3),3)
  geometry.setAttribute('position',coords)
  geometry.setIndex(Array.from({length:52},(_,k)=>[0,k+1,k+2]).flat())
  const m=new T.MeshBasicMaterial({color:i<2?0x267dff:0xff5524,transparent:true,opacity:.175,depthWrite:false,side:T.DoubleSide})
  const fan=mesh(stage,geometry,m,0,.006,0,false)
  fan.frustumCulled=false
  return fan
}
const entities=Array.from({length:7},(_,i)=>{
  const g=new T.Group()
  stage.add(g)
  const obj={g,shadow:contact(stage,0,.007,0,i<4?.64:1,i<4?.5:1)}
  if(i<4){
    Object.assign(obj,robot(g,i))
    obj.cone=cone(i)
  }else if(i<6)obj.latch=crate(g)
  else wedge(g)
  return obj
})

let yaw=.32, elevation=.93, zoom=1, cones=true, frame, layout='', drag=null, changed=true
let w=0,h=0
function fit(){
  w=canvas.clientWidth;h=canvas.clientHeight
  renderer.setSize(w,h,false)
  const extent=6.32*(Math.abs(Math.cos(yaw))+Math.abs(Math.sin(yaw)))
  const size=Math.max(extent*w/Math.max(w-40,1)*h/w, (extent*Math.sin(elevation)+.48)*h/Math.max(h-78,1))/zoom
  Object.assign(camera,{left:-size*w/h/2,right:size*w/h/2,top:size/2,bottom:-size/2})
  camera.position.set(13*Math.cos(elevation)*Math.sin(yaw),13*Math.sin(elevation),13*Math.cos(elevation)*Math.cos(yaw))
  camera.lookAt(0,0,0)
  camera.updateProjectionMatrix()
  camera.updateMatrixWorld()
  changed=true
}
new ResizeObserver(fit).observe(canvas)
canvas.onpointerdown=e=>{if(frame?.mode!=='watch')return;drag=[e.clientX,e.clientY,yaw,elevation];canvas.setPointerCapture(e.pointerId)}
canvas.onpointermove=e=>{
  if(!drag||frame?.mode!=='watch')return
  yaw=drag[2]-(e.clientX-drag[0])*.007
  elevation=T.MathUtils.clamp(drag[3]+(e.clientY-drag[1])*.006,.5,1.52)
  fit()
}
canvas.onpointerup=canvas.onpointercancel=()=>drag=null
canvas.onwheel=e=>{if(frame?.mode!=='watch')return;e.preventDefault();zoom=T.MathUtils.clamp(zoom*Math.exp(-e.deltaY*.001),.72,1.85);fit()}
document.querySelector('#camera').onclick=canvas.ondblclick=()=>{yaw=.32;elevation=.93;zoom=1;fit()}
document.querySelector('#cones').onclick=e=>{cones=!cones;e.currentTarget.classList.toggle('on',cones);changed=true}
const eye = new T.PerspectiveCamera(70,1,.012,28)
scene.add(eye)
const edge = new T.Group()
stage.add(edge)
for(let i=0;i<4;i++){
  const panel=new T.Group()
  edge.add(panel)
  panel.rotation.y=i*Math.PI/2
  box(panel,0x9bbaa9,6,.65,.09,0,.31,2.907,.01).castShadow=false
  box(panel,0x49746f,6,.1,.11,0,.095,2.906,.005).castShadow=false
  box(panel,0x355953,6,.055,.13,0,.633,2.906,.015).castShadow=false
  for(let j=-2;j<=2;j++){
    box(panel,0x77988a,.035,.48,.03,j,.38,2.855,.005).castShadow=false
    for(const d of [-1,1])box(panel,0xf7e5ac,.15,.025,.018,j+d*.28,.55,2.852,.003).castShadow=false
  }
}
const hands=[-1,1].map(s=>{
  const b=ball(eye,blue,s*.07,-.06,-.13,.026,.032,.04)
  b.castShadow=false
  b.receiveShadow=false
  return b
})
const sky=texture((c,n)=>{
  const g=c.createLinearGradient(0,0,0,n)
  g.addColorStop(0,'#8ccde6');g.addColorStop(.61,'#fcf5de');g.addColorStop(1,'#f3e9d0')
  c.fillStyle=g;c.fillRect(0,0,n,n)
})
const minimap=document.querySelector('#map')
function drawMap(s,id){
  const ctx=minimap.getContext('2d'), u=minimap.width/6
  ctx.clearRect(0,0,minimap.width,minimap.height)
  ctx.fillStyle='#f6f1d6';ctx.fillRect(0,0,6*u,6*u)
  ctx.fillStyle='#355953'
  for(const [x,y,w,d] of s.walls)ctx.fillRect((x-w)*u,(6-y-d)*u,2*w*u,2*d*u)
  s.poses.forEach(([x,y,z,a],i)=>{
    if(i<4&&s.active&&!s.active.includes(i))return
    ctx.save()
    ctx.translate(x*u,(6-y)*u);ctx.rotate(-a)
    ctx.fillStyle=i<2?'#1966df':i<4?'#f44825':i<6?'#bd793a':'#e8a028'
    if(i>=4)ctx.fillRect(-.24*u,-.24*u,.48*u,.48*u)
    else{
      ctx.beginPath();ctx.arc(0,0,.2*u,0,2*Math.PI);ctx.fill()
      if(i===id){
        ctx.strokeStyle='#fff';ctx.lineWidth=5;ctx.stroke()
        ctx.beginPath();ctx.moveTo(-.17*u,.25*u);ctx.lineTo(.17*u,.25*u);ctx.lineTo(0,.49*u);ctx.fill()
      }
    }
    ctx.restore()
  })
}

const motion=new LiveMotion()
let fov=0,meter=false,draws=0,interval=0
export function configure(opts){
  fov=opts.fov
  meter=opts.meter
  document.getElementById('fpsCount').hidden=!meter
  const [scale,res]=({fast:[1,0],normal:[1.4,1024],high:[2,2048]})[opts.quality]
  renderer.setPixelRatio(Math.min(devicePixelRatio,scale))
  renderer.shadowMap.enabled=!!res
  if(res&&res!==sun.shadow.mapSize.x){
    sun.shadow.map?.dispose()
    sun.shadow.map=null
    sun.shadow.mapSize.set(res,res)
  }
  fit()
}
export function update(data,replay=false){
  motion.push(data,performance.now(),replay)
  frame=data
  changed=true
}
function position(s){
  // A map number can belong to either the classic or the uniform-spawn quadrant.
  const wallKey=JSON.stringify(s.walls)
  if(layout!==wallKey){buildWalls(s.walls);layout=wallKey}
  entities.forEach(({g,shadow,body,feet,latch,cone},i)=>{
    if(body&&s.active&&!s.active.includes(i))return
    const [x,y,z,a]=s.poses[i]
    g.position.set(x-3,z,3-y);g.rotation.y=a
    shadow.position.set(x-3,.007,3-y)
    if(latch){
      latch.visible=!!s.locks[i-4]
      latch.children[0].material=solid(s.locks[i-4]===1?blue:red)
    }
    if(!body)return
    const stride=s.actions?.[i].slice(0,2).some(v=>v!==5)?Math.sin((s.clock??s.t)*.56):0
    body.position.y=Math.abs(stride)*.015
    feet[0].position.z=.024+stride*.05;feet[1].position.z=.024-stride*.05
    if(!cones||s.mode&&s.mode!=='watch')return
    const attr=cone.geometry.attributes.position
    cone.position.set(x-3,.006,3-y)
    s.fans[i].forEach((r,k)=>{
      const angle=a+(k/52-.5)*.75*Math.PI
      attr.setXYZ(k+1,r*Math.sin(angle),0,r*Math.cos(angle))
    })
    attr.needsUpdate=true
  })
}
function supportingProp(s,id,i){
  if(!s.active||i<4)return false
  if(s.grip[id]===i)return true
  // The centre of a ramp can leave the sight cone while a foot is still
  // on it. Test the footprint in the prop's own coordinates, per viewer.
  const [x,y,z]=s.poses[id], [u,v,h,angle]=s.poses[i]
  const dx=x-u,dy=y-v
  const lateral=dx*Math.cos(angle)+dy*Math.sin(angle)
  const along=dx*Math.sin(angle)-dy*Math.cos(angle)
  if(Math.abs(lateral)>.33||Math.abs(along)>.37)return false
  return i===6?z-h>=Math.min(.29,along+.035):z-h>.24
}
function draw(s,id,x,width){
  const fps=id>=0
  const follow=fps&&s.third
  renderer.setViewport(x,0,width,h)
  renderer.setScissor(x,0,width,h)
  scene.background=fps?sky:null
  edge.visible=fps
  entities.forEach(({g,shadow,cone},i)=>{
    // Each pass must restore visibility, including shadows, for its own viewer.
    const present=i>=4||!s.active||s.active.includes(i)
    g.visible=shadow.visible=present&&(!fps||(i===id?!!follow:!!s.local[id][i]||supportingProp(s,id,i)))
    if(cone)cone.visible=present&&!fps&&cones&&!(s.god&&i<2)
  })
  for(const hand of hands)hand.visible=fps&&!follow
  if(!fps){
    const old=camera.right
    camera.right=old*width/w;camera.left=-camera.right
    const prev=camera.zoom
    if(width!==w)camera.zoom=Math.min(1,2*camera.right/8.6)*zoom
    camera.updateProjectionMatrix()
    renderer.render(scene,camera)
    camera.right=old;camera.left=-old;camera.zoom=prev;camera.updateProjectionMatrix()
    return
  }
  const [px,py,z,a]=s.poses[id]
  const aspect=width/h, up=id===s.slots[0]||s.mode==='seek'?s.pitch||0:0
  eye.aspect=aspect
  if(follow){
    // Fixed boom above the low walls. A wall beside the player must not
    // accelerate the camera forwards or backwards.
    const back=.78, rise=1.16
    const dx=Math.sin(a),dz=Math.cos(a)
    eye.fov=T.MathUtils.clamp(fov||(aspect<1.1?75:63),55,90)
    eye.position.set(px-3-dx*back,z+rise,3-py-dz*back)
    const ahead=.62+.18*up
    eye.lookAt(px-3+dx*ahead,z+up*.26,3-py+dz*ahead)
    eye.updateProjectionMatrix()
    renderer.render(scene,eye)
    return
  }
  eye.fov=fov||T.MathUtils.clamp(T.MathUtils.radToDeg(2*Math.atan(1.28/aspect)),64,91)
  eye.updateProjectionMatrix()
  eye.position.set(px-3,z+.025,3-py)
  eye.lookAt(px-3+Math.sin(a),z+.025+Math.tan(up-.035),3-py+Math.cos(a))
  const hh=.13*Math.tan(T.MathUtils.degToRad(eye.fov/2))
  hands.forEach((hand,j)=>{
    hand.material=solid(id<2?blue:red)
    hand.position.set((j?1:-1)*hh*aspect*.72,-hh*(s.grip[id]<0?1.07:.86),-.13)
  })
  renderer.render(scene,eye)
}
function render(){
  requestAnimationFrame(render)
  if(!w||!frame||(!changed&&!motion.active))return
  const now=performance.now()
  changed=false
  paint(motion.active?motion.at(now):frame)
  if(meter){
    draws++
    if(now-interval>=600){
      document.getElementById('fpsCount').textContent=Math.round(draws*1000/(now-interval))+' FPS'
      interval=now;draws=0
    }
  }
}
export function paint(frameToDraw=frame){
  const frame=frameToDraw
  const {mode,slots,compare}=frame
  const pov=mode==='hide'?slots[0]:mode==='seek'?slots[1]:-1
  const split=mode==='dual'||compare
  const half=Math.floor(w/2)
  position(frame)
  renderer.setScissorTest(true)
  if(split){
    draw(frame,compare?-1:slots[0],0,half)
    if(compare)position(compare)
    draw(compare||frame,compare?-1:slots[1],half,w-half)
  }else draw(frame,pov,0,w)
  renderer.setScissorTest(false)
  minimap.hidden=!(frame.god&&(mode==='dual'||mode==='hide'))
  if(!minimap.hidden)drawMap(frame,slots[0])
}
fit()
render()
