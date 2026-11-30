"""Run the image policy against the B601 simulator with a finite SSH worker."""
import argparse
import base64
import io
import json
from pathlib import Path
import subprocess
import sys

from transport import ModelConnection
from PIL import Image

p=argparse.ArgumentParser()
p.add_argument("--repo",type=Path,required=True)
p.add_argument("--episodes",type=Path,required=True)
p.add_argument("--output",type=Path,required=True)
p.add_argument("--ssh-host",required=True)
p.add_argument("--remote-relay",required=True)
p.add_argument("--remote-job",required=True)
p.add_argument("--adapter",required=True)
a=p.parse_args()
repo=a.repo.resolve()
sys.path.insert(0,str(repo))
from core.config import load_yaml
from core.launch import make_controller, make_session, resolve_z_floor_name
from core.record.episode_logger import EpisodeLogger
from scripts.rebot.generate_sim_demos import configure_rendering, TASK
from core.runners.mvtoken import MvTokenRunner, HISTORY_ATOMS
import shlex

out=a.output.resolve()
out.mkdir(parents=True,exist_ok=False)
def dump(p,obj):
    p.write_text(json.dumps(obj,indent=2)+"\n")
def img64(img):
    b=io.BytesIO()
    Image.fromarray(img).save(b,format="PNG")
    return base64.b64encode(b.getvalue()).decode()
plan=json.loads(a.episodes.read_text())
cfgfile=repo/"configs/robot_rebot_sim_smoke.yaml"
cfg=load_yaml(cfgfile)
prims=load_yaml(repo/cfg["primitives_config"])
template=(repo/"prompts/v3/mvtoken_generator_lite.txt").read_text()
args=argparse.Namespace(mock_robot=True,mock_cameras=True,no_z_floor=False,z_floor_m=None,z_floor=False,z_floor_name=None,robot_config=str(cfgfile))
resolve_z_floor_name(cfg,args)
dump(out/"protocol.json",dict(episodes=plan,cap=80,task=TASK,renderer=configure_rendering(),repo_head=subprocess.check_output(["git","-C",str(repo),"rev-parse","HEAD"],text=True).strip(),sim_config=cfgfile.name,primitives=prims,adapter=a.adapter,success="model DONE after observed hold and release, open jaw >=0.060m, cube detached inside target"))
summary=[]
with (out/"worker.log").open("w") as errors:
    remote=shlex.join(["python3", "-u", a.remote_relay, "connect", a.remote_job])
    command=["ssh", "-o", "StrictHostKeyChecking=yes", "-o", "BatchMode=yes", "-o", "ConnectTimeout=30", a.ssh_host, remote]
    connection=ModelConnection(command, errors)
    try:
        ready=connection.connect()
        if ready["adapter"] != a.adapter:
            raise RuntimeError("The remote adapter does not match the protocol")
        dump(out/"model.json",ready)
        print("Loaded",ready,flush=True)
        for ep in plan:
            cfg["robot"]["sim_world"].update(cube_xy=ep["cube_xy"],target_xy=ep["target_xy"])
            log=EpisodeLogger(out/ep["name"],task_id=0)
            log.write_metadata(ep)
            history=[]
            held=released=False
            reason="step_limit"
            with make_session(cfg,args,"rebot") as session:
                ctl=make_controller(cfg,prims,session,args,"rebot")
                ctl.sync_from_robot()
                ctl.step("RELEASE")
                with (log.run_dir/"decisions.jsonl").open("w",buffering=1) as trace:
                    for step in range(80):
                        obs=session.get_observation()
                        text=template.format(task=TASK,recent_moves=MvTokenRunner._recent_moves_text(history))
                        req={"text":text,"images":[img64(obs[k]) for k in ("agentview","wrist")]}
                        reply=connection.predict(req)
                        act=reply["answer"]
                        before=session.world.state()
                        before["cube_pos"]=before["cube_pos"].tolist()
                        if act not in {"MV_FWD","MV_BACK","MV_LEFT","MV_RIGHT","MV_UP","MV_DOWN","GRASP","RELEASE","DONE"}:
                            reason="invalid_action"
                            note=""
                        else:
                            note="" if act=="DONE" else ctl.step(act).note
                        after=session.world.state()
                        after["cube_pos"]=after["cube_pos"].tolist()
                        width=float(session.robot.get_gripper_position()[0])
                        held=held or bool(after["held"])
                        released=released or (act=="RELEASE" and before["held"] and not after["held"])
                        success=bool(act=="DONE" and held and released and session.world.cube_on_target() and width>=0.060)
                        record=dict(i=step,act=act,token=act,before=before,after=after,width_after=width,on_target=bool(session.world.cube_on_target()),note=note,prompt=text,reply=reply,success=success)
                        trace.write(json.dumps(record)+"\n")
                        display_record = dict(record, act="INVALID", token="INVALID") if reason=="invalid_action" else record
                        log.log_step(step,obs["agentview"],obs["wrist"],display_record)
                        if act=="DONE": reason="success" if success else "premature_done"
                        if reason!="step_limit": break
                        if act in HISTORY_ATOMS: history=[act,*history][:5]
                    row=dict(episode=ep["name"],steps=step+1,success=success,reason=reason,held=held,released=released,final_state=after,final_width=width,log=str(log.run_dir.relative_to(out)))
                    log.write_summary(row)
                    log.close(success, fps=2)
                    summary.append(row)
                    dump(out/"results.json",summary)
                    print(json.dumps(row),flush=True)
    finally:
        connection.close(complete=len(summary)==len(plan))
