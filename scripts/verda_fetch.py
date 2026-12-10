import argparse
import os
import subprocess
import tarfile
import time
from pathlib import Path

from verda import VerdaClient
from verda.constants import Actions


def wait_ssh(ip, timeout=900):
    t0 = time.time()
    while time.time() - t0 < timeout:
        ok = subprocess.run(["ssh", "-o", "ConnectTimeout=10", "-o", "StrictHostKeyChecking=accept-new", f"root@{ip}", "true"], stdin=subprocess.DEVNULL, capture_output=True).returncode == 0
        if ok:
            return
        time.sleep(10)
    raise TimeoutError(ip)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--volume", required=True)
    p.add_argument("--remote", default="/root/results_vangogh.tgz")
    p.add_argument("--dest", default="runs")
    p.add_argument("--location", default="FIN-01")
    p.add_argument("--instance-type", default="CPU.4V.16G")
    p.add_argument("--keep-volume", action="store_true")
    args = p.parse_args()

    v = VerdaClient(os.environ["VERDA_CLIENT_ID"], os.environ["VERDA_CLIENT_SECRET"])
    keys = [k.id for k in v.ssh_keys.get()]
    inst = v.instances.create(instance_type=args.instance_type, image=args.volume, ssh_key_ids=keys, hostname="nerfedit-fetch", description="fetch results", location=args.location)
    try:
        for _ in range(90):
            x = v.instances.get_by_id(inst.id)
            if x.status == "running" and x.ip:
                break
            time.sleep(10)
        print(f"instance {inst.id} at {x.ip}", flush=True)
        wait_ssh(x.ip)
        dest = Path(args.dest)
        dest.mkdir(parents=True, exist_ok=True)
        local = dest / Path(args.remote).name
        subprocess.run(["scp", f"root@{x.ip}:{args.remote}", str(local)], check=True)
        subprocess.run(["scp", f"root@{x.ip}:/root/finish.log", str(dest / "finish.log")], check=False)
        with tarfile.open(local) as tar:
            tar.extractall(Path("."), filter="data")
        print(f"downloaded and extracted {local}", flush=True)
        downloaded = True
    except Exception as e:
        print(f"fetch failed: {e}", flush=True)
        downloaded = False
    if downloaded and not args.keep_volume:
        v.instances.action(inst.id, Actions.DELETE, volume_ids=[args.volume], delete_permanently=True)
        print("instance and volume deleted", flush=True)
    else:
        v.instances.action(inst.id, Actions.DELETE)
        print("instance deleted, volume kept", flush=True)


if __name__ == "__main__":
    main()
