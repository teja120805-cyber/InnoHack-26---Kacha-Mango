"""
dashboard.py — read-only Flask dashboard (P2). Launched from main.py in a
daemon thread, wrapped so a failure here NEVER stops the sorting loop.

It only READS shared state and files. There are deliberately NO servo/actuator
control endpoints. The one write path, POST /api/background, just sets a flag
the vision loop consumes on its next iteration — Flask never touches the camera.

Key correctness notes:
  * app.run(..., threaded=True): without it the MJPEG generator blocks
    /api/status forever and the sorter looks hung.
  * The stream route only READS pre-encoded bytes from state.get_frame(). The
    vision loop encodes once per iteration; we never encode in the route.
"""
import time

from flask import Flask, Response, jsonify, request, send_from_directory

import config
import logger
import state

app = Flask(__name__)

PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>Waste Sorter</title>
<style>
  body{font-family:system-ui,monospace;margin:0;background:#111;color:#eee}
  #bar{background:#c0392b;color:#fff;text-align:center;padding:6px;display:none}
  .wrap{display:flex;flex-wrap:wrap;gap:12px;padding:12px}
  .col{flex:1;min-width:320px}
  img#stream{width:100%;background:#000;border:1px solid #333}
  .box{background:#1c1c1c;border:1px solid #333;border-radius:6px;padding:10px;margin-bottom:12px}
  .big{font-size:26px;font-weight:bold}
  .row{display:flex;justify-content:space-between;padding:2px 0;border-bottom:1px solid #262626}
  .pb{height:20px;background:#333;border-radius:3px;overflow:hidden;margin:3px 0}
  .pf{height:100%;color:#000;font-size:12px;text-align:right;padding-right:4px;white-space:nowrap}
  .ind{display:inline-block;padding:4px 10px;border-radius:4px;background:#444;margin-right:6px}
  .on{background:#27ae60;color:#000}.off{background:#444}
  .thumbs{display:flex;flex-wrap:wrap;gap:6px}
  .thumbs a{color:#9cf;font-size:11px;text-align:center}
  .thumbs img{width:90px;height:68px;object-fit:cover;border:1px solid #333;display:block}
  table{width:100%;border-collapse:collapse}td{padding:2px 4px}
</style></head><body>
<div id="bar">DISCONNECTED — retrying…</div>
<div class="wrap">
  <div class="col" style="flex:2">
    <div class="box"><img id="stream" src="/stream.mjpg" alt="live"></div>
    <div class="box">
      <button onclick="fetch('/api/background',{method:'POST'})">Re-capture background</button>
    </div>
  </div>
  <div class="col">
    <div class="box">
      <div>STATE</div><div class="big" id="state">—</div>
      <div class="big" id="label">—</div>
      <div id="reason" style="color:#aaa"></div>
    </div>
    <div class="box">
      <div>CV probabilities</div>
      <div class="pb"><div class="pf" id="p_plastic" style="background:#3498db;width:0%"></div></div>
      <div class="pb"><div class="pf" id="p_metal" style="background:#bbb;width:0%"></div></div>
      <div class="pb"><div class="pf" id="p_organic" style="background:#2ecc71;width:0%"></div></div>
    </div>
    <div class="box">
      <span class="ind" id="ir">IR</span><span class="ind" id="metal">METAL</span>
      <div class="row"><span>contour area</span><span id="area">—</span></div>
      <div class="row"><span>gate</span><span id="gate">—</span></div>
      <div class="row"><span>chute</span><span id="chute">—</span></div>
      <div class="row"><span>faults</span><span id="faults">0</span></div>
      <div class="row"><span>last fault</span><span id="lastfault">—</span></div>
      <div class="row"><span>uptime</span><span id="uptime">0</span></div>
    </div>
  </div>
</div>
<div class="wrap">
  <div class="col"><div class="box"><div>Counts</div><table id="counts"></table></div></div>
  <div class="col" style="flex:2"><div class="box"><div>Recent</div><div class="thumbs" id="recent"></div></div></div>
</div>
<script>
const $=id=>document.getElementById(id);
function setbar(id,v){const e=$(id);e.style.width=Math.round(v*100)+'%';e.textContent=Math.round(v*100)+'%';}
async function poll(){
  try{
    const s=await (await fetch('/api/status')).json();
    $('bar').style.display='none';
    $('state').textContent=s.system.state;
    $('label').textContent=s.current.label? (s.current.label+' '+s.current.confidence):'—';
    $('reason').textContent=s.current.reason||'';
    const p=s.current.cv_probs||{};
    setbar('p_plastic',p.plastic||0);setbar('p_metal',p.metal||0);setbar('p_organic',p.organic||0);
    $('ir').className='ind '+(s.sensors.ir_present?'on':'off');
    $('metal').className='ind '+(s.sensors.metal_flag?'on':'off');
    $('area').textContent=s.current.contour_area;
    $('gate').textContent=s.servo.gate+(s.servo.moving?' (chute moving)':'');
    $('chute').textContent=s.servo.chute;
    $('faults').textContent=s.system.fault_count;
    $('lastfault').textContent=s.system.last_fault||'—';
    $('uptime').textContent=s.system.uptime_s+'s';
    let ch='';for(const k in s.counts){ch+='<tr><td>'+k+'</td><td>'+s.counts[k]+'</td></tr>';}
    $('counts').innerHTML=ch;
    let rc='';for(const e of s.recent){rc+='<a href="/snapshot/'+e.image_id+'.jpg" target="_blank">'+
      '<img src="/snapshot/'+e.image_id+'.jpg" onerror="this.style.opacity=0.2">'+e.label+'</a>';}
    $('recent').innerHTML=rc;
  }catch(err){ $('bar').style.display='block'; }  // keep polling regardless
}
setInterval(poll,500); poll();
</script>
</body></html>"""


@app.route("/")
def index():
    return PAGE


@app.route("/api/status")
def api_status():
    return jsonify(state.snapshot())


@app.route("/api/events")
def api_events():
    n = request.args.get("n", default=50, type=int)
    return jsonify(logger.read_events(n))


@app.route("/snapshot/<image_id>.jpg")
def snapshot(image_id):
    return send_from_directory(str(config.EVENTS_DIR), f"{image_id}.jpg")


@app.route("/api/background", methods=["POST"])
def api_background():
    # Only sets a flag; the vision loop acts on it. Never touch the camera here.
    state.request_background()
    return jsonify({"ok": True})


@app.route("/stream.mjpg")
def stream():
    def gen():
        period = 1.0 / config.STREAM_FPS
        while True:
            frame = state.get_frame()
            if frame is None:
                time.sleep(period)      # yield nothing gracefully until a frame exists
                continue
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")
            time.sleep(period)
    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")


def run():
    # threaded=True is REQUIRED: the MJPEG generator would otherwise block
    # /api/status. use_reloader=False because we run inside a daemon thread.
    app.run(host=config.DASH_HOST, port=config.DASH_PORT, threaded=True, use_reloader=False)


if __name__ == "__main__":
    run()
