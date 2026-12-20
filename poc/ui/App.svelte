<script>
  let password='', status='', signedIn=false, busy=false, runs=[];
  let fleet='A', mode='schedule';
  async function api(path, body) {
    const r=await fetch('/api/'+path,body ? {
      method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)
    } : {});
    if(!r.ok) throw Error('Request failed ('+r.status+'). Check your session and inputs.');
    return r;
  }
  async function login(event) {
    event.preventDefault();
    try {
      await api('login',{user:'analyst',password});
      signedIn=true;
      status='';
      password='';
      const id=location.hash.slice(1);
      if(/^[0-9a-f-]{36}$/.test(id)) await load(id);
    } catch(error) {status=error.message}
  }
  async function load(id) {
    busy=true;
    try {
      for(let i=0;i<240;i++){
        const run=await (await api('jobs/'+id)).json();
        status=run.status;
        if(run.status==='succeeded'){
          runs=[run,...runs.filter(item=>item.id!==run.id)];
          location.hash=id;
          return;
        }
        if(!['running','queued'].includes(run.status))return;
        await new Promise(resolve=>setTimeout(resolve,500));
      }
      status='Waiting for the worker. Reload this run to check progress.';
    } finally {busy=false}
  }
  async function submit(){
    busy=true;
    try {
      const r=await api('analyses',{key:crypto.randomUUID(),mode,fleet,lanes:1});
      const {id}=await r.json();
      location.hash=id;
      await load(id);
    } catch(error) {status=error.message}
    finally {busy=false}
  }
</script>
<header>TRANSIT EMISSIONS &nbsp; / &nbsp; ROUTE 1 STUDY</header>
<section>
<h1>Compare two bus fleets</h1>
<p>Six scheduled trips · MBTA route 1 · 16 December 2026</p>
{#if !signedIn}
<form onsubmit={login}>
<label>Analyst password <input type="password" bind:value={password} required /></label>
<button>Sign in</button></form>
{:else}
<div class="controls">
<label>Illustrative diesel fleet
<select bind:value={fleet}><option value="A">A · 2015 buses</option><option value="B">B · Half 2015, half 2018</option></select></label>
<label>Travel time
<select bind:value={mode}><option value="schedule">Timetable</option><option value="model">Route 1 model · experimental</option></select></label>
<button disabled={busy} onclick={submit}>Run analysis</button>
</div>
<p>Both fleets cover the same distance. Fleet B splits vehicle kilometres equally between model years. The model uses 2024 observations to test how changing speed affects estimates.</p>
{#each runs as run}
<article><div>Fleet {run.fleet} · {run.mode==='model'?'Experimental model':'Timetable'}<br/><small>{run.segments} segments · {run.km.toFixed(3)} km</small></div>
<strong>{(run.grams/1000).toFixed(3)} kg CO₂</strong></article>
{/each}
{#if runs.length>1 && runs[0].mode===runs[1].mode && runs[0].fleet!==runs[1].fleet}
<p>Fleet B minus fleet A under this speed assumption <b>{((runs.slice(0,2).find(x=>x.fleet==='B').grams-runs.slice(0,2).find(x=>x.fleet==='A').grams)/1000).toFixed(3)} kg CO₂</b></p>
{/if}
{/if}
<p role="status">{status}</p>
<footer>Modelled running exhaust · MOVES 2020 · 100 m resolution<br/>These estimates describe hypothetical fleets and fixed service.</footer>
</section>
<style>
:global(body){font:17px/1.55 system-ui;background:#f1f5f5;color:#163751}
header{background:#103249;color:white;letter-spacing:2px;padding:20px 6%;font-size:13px}
section{max-width:820px;margin:5vh auto;padding:0 24px}
h1{font-size:clamp(28px,5vw,46px);letter-spacing:-1.6px;margin:0}
p,footer,small{color:#456174}form,.controls,article{display:flex;flex-wrap:wrap;gap:18px;align-items:end;background:white;padding:24px;border-radius:10px;margin:12px 0}
label{display:grid;gap:8px;flex:1;font-weight:600}input,button,select{font:inherit;padding:12px;border:1px solid #96acb6;border-radius:6px}
button{background:#006c60;color:white;cursor:pointer}button:disabled{opacity:.5}article{justify-content:space-between;align-items:center}strong{font-size:26px;color:#006c60}footer{font-size:14px;margin-top:32px}
</style>
