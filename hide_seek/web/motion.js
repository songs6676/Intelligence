// Render coordinates only. Keep masks, score, actions and labels from one real tick.
export function blend(a,b,t,base=a){
  if(!a||!b||a.seed!==b.seed||b.t!==a.t+1)return base
  const poses=a.poses.map((p,id)=>p.map((n,k)=>{
    const d=b.poses[id][k]-n
    return n+t*(k===3?Math.atan2(Math.sin(d),Math.cos(d)):d)
  }))
  return {...base,poses,clock:a.t+t,pitch:(a.pitch||0)*(1-t)+(b.pitch||0)*t}
}

export function sample(frames,i){
  const j=Math.floor(i)
  return i===j?frames[j]:blend(frames[j],frames[j+1],i-j)
}

// The render clock follows simulation time. Re-anchoring on every WebSocket
// delivery transfers event-loop jitter directly into the camera velocity.
export class LiveMotion {
  frames=[]
  active=false

  push(next,now,replay){
    const last=this.frames.at(-1)
    const continuous=!replay&&next.running&&!next.fast&&last?.running&&!last.fast&&
      next.t===last.t+1&&next.seed===last.seed&&next.hz===last.hz&&
      next.mode===last.mode&&next.god===last.god&&next.stage===last.stage&&
      next.slots.every((id,i)=>id===last.slots[i])
    if(!continuous){
      this.frames=replay?[]:[next]
      this.drawTime=now
      this.cursor=next.t
      this.active=false
      this.buffering=true
      return
    }
    this.frames.push(next)
    // After a stall, time spent without samples isn't time to fast-forward.
    if(!this.active)this.drawTime=now
    this.active=true
  }

  at(now){
    const last=this.frames.at(-1)
    const dt=Math.max(0,Math.min(50,now-this.drawTime))*last.hz/1000
    this.drawTime=now
    if(this.buffering&&last.t-this.cursor<2)return this.frames[0]
    this.buffering=false
    const lag=last.t-this.cursor
    const rate=lag>2.9?1.06:lag<1.25?.95:1
    this.cursor=Math.min(last.t,this.cursor+dt*rate)
    while(this.frames.length>1&&this.frames[1].t<=this.cursor)this.frames.shift()
    this.active=this.cursor<last.t
    if(!this.active)return last
    // Draw the mask and the pose at the same time, including at wall edges.
    return blend(this.frames[0],this.frames[1],this.cursor-this.frames[0].t)
  }
}
