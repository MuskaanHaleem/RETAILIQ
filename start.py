from pathlib import Path
import os,sys,socket,subprocess,time,webbrowser,urllib.request
here=Path(__file__).resolve().parent
root=here.parent
def launch():
    if not (root/'.env').is_file():raise SystemExit('Place this V12 folder directly inside the original IDEAS_Retail_ML folder next to .env, data and reports.')
    for port in (5173,):
        with socket.socket() as sock:
            try:sock.bind(('127.0.0.1',port))
            except OSError:raise SystemExit(f'Port {port} is busy. Stop the old server first.')
    env=dict(os.environ,IDEAS_MODE='local',IDEAS_PUBLIC_ORIGIN='http://127.0.0.1:5173',IDEAS_DATA_ROOT=str(root),PYTHONPATH=str(here/'backend'))
    processes=[]
    try:
        for command,folder in [([sys.executable,'-m','uvicorn','local_server:app','--host','127.0.0.1','--port','5173'],here)]:
            processes.append(subprocess.Popen(command,cwd=folder,env=env))
        for _ in range(120):
            if any(p.poll() is not None for p in processes):raise SystemExit('A server exited. Check the message above.')
            try:
                for url in ('http://127.0.0.1:5173/api/health',):
                    with urllib.request.urlopen(url,timeout=2) as r:assert r.status==200
                break
            except OSError:time.sleep(1)
        else:raise SystemExit('Startup timed out. Check the terminal messages.')
        print('Open http://127.0.0.1:5173  |  Press Ctrl+C here to stop the server.',flush=True)
        webbrowser.open('http://127.0.0.1:5173')
        while all(p.poll() is None for p in processes):time.sleep(1)
    except KeyboardInterrupt:pass
    finally:
        for p in processes:
            if p.poll() is None:p.terminate()
if __name__=='__main__':launch()
