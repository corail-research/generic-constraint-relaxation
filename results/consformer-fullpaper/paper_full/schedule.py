"""Install the per-campaign, read-only report refresher on the owning Mac."""
from dispatch import WORK,TOP,HERE
from pathlib import Path
import os,sys,subprocess,plistlib
label='com.leoboisvert.consformer-fullpaper-20261213'
if __name__=='__main__':
    destination=Path.home()/'Library/LaunchAgents'/(label+'.plist')
    body=dict(Label=label,RunAtLoad=True,StartInterval=300,WorkingDirectory=str(WORK),
              ProgramArguments=[sys.executable,'-Bu',str(HERE/'refresh.py'),'--scheduled'],
              EnvironmentVariables=dict(EAI_PROFILE='yul201',PATH='/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin'),
              StandardOutPath=str(TOP/'monitor.log'),StandardErrorPath=str(TOP/'monitor.err'))
    with destination.open('xb') as f:plistlib.dump(body,f)
    subprocess.run(['plutil','-lint',str(destination)],check=True)
    subprocess.run(['launchctl','bootstrap',f'gui/{os.getuid()}',str(destination)],check=True)
