'use strict';
const byId=id=>document.getElementById(id);
let active=false,startTime=0,events=[],pressed=new Map(),keyIds=new Map(),holds=[],moves=0,timer=null;
const canvas=byId('path'),ctx=canvas.getContext('2d');let previous=null;
function now(){return (performance.now()-startTime)/1000;}
function refresh(){byId('keys').textContent=holds.length;byId('moves').textContent=moves;byId('hold').textContent=holds.length?Math.round(1000*holds.reduce((a,b)=>a+b,0)/holds.length):'—';if(active)byId('elapsed').textContent=Math.floor(now());byId('export').disabled=!events.length;}
function stop(){active=false;pressed.clear();previous=null;clearInterval(timer);byId('stop').disabled=true;byId('start').disabled=false;byId('status').textContent='Recording stopped. Data remains only in this page.';refresh();}
function clear(){stop();events=[];holds=[];moves=0;keyIds.clear();byId('typing').value='';byId('elapsed').textContent='0';ctx.clearRect(0,0,canvas.width,canvas.height);byId('status').textContent='Session cleared';refresh();}
function record(e){if(events.length>=50000){stop();byId('status').textContent='Session limit reached. Export or clear to continue.';return;}events.push(e);}
byId('start').onclick=()=>{if(!byId('consent').checked){byId('status').textContent='Please give consent before recording.';return;}clear();startTime=performance.now();active=true;byId('start').disabled=true;byId('stop').disabled=false;byId('status').textContent='Recording inside this panel';timer=setInterval(refresh,250);byId('typing').focus();};
byId('stop').onclick=stop;byId('reset').onclick=clear;byId('consent').onchange=()=>{if(!byId('consent').checked)stop();};
byId('typing').addEventListener('keydown',e=>{if(!active||e.repeat)return;if(!keyIds.has(e.code))keyIds.set(e.code,keyIds.size+1);const id=keyIds.get(e.code),t=now();pressed.set(e.code,t);record({time:t,event:'keydown',key_id:id});});
byId('typing').addEventListener('keyup',e=>{if(!active||!pressed.has(e.code))return;const t=now();holds.push(t-pressed.get(e.code));pressed.delete(e.code);record({time:t,event:'keyup',key_id:keyIds.get(e.code)});});
byId('typing').addEventListener('blur',()=>pressed.clear());
for(const type of ['mousemove','mousedown','mouseup'])byId('panel').addEventListener(type,e=>{if(!active)return;const rect=byId('panel').getBoundingClientRect();record({time:now(),event:type,x:e.clientX-rect.left,y:e.clientY-rect.top});if(type==='mousemove')moves++;if(e.target===canvas&&type==='mousemove'){const r=canvas.getBoundingClientRect(),x=(e.clientX-r.left)*canvas.width/r.width,y=(e.clientY-r.top)*canvas.height/r.height;if(previous){ctx.beginPath();ctx.moveTo(...previous);ctx.lineTo(x,y);ctx.strokeStyle='#8dddc8';ctx.lineWidth=2;ctx.stroke();}previous=[x,y];}else previous=null;});
canvas.addEventListener('mouseleave',()=>previous=null);window.addEventListener('blur',()=>{if(active)stop();});document.addEventListener('visibilitychange',()=>{if(document.hidden&&active)stop();});
byId('export').onclick=()=>{const blob=new Blob([JSON.stringify({schema:'behaviorlab-demo-v1',units:{time:'seconds',coordinates:'panel pixels'},not_training_dataset:true,events},null,2)],{type:'application/json'});const u=URL.createObjectURL(blob),a=document.createElement('a');a.href=u;a.download='behavior-session.json';a.click();setTimeout(()=>URL.revokeObjectURL(u),1000);};
