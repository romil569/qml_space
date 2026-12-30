# Joins the recorded demo scenes (out/<scene>/*.jpg and card1-3.png, not in this repository) into demo.mp4. Needs ffmpeg.
cd "$(dirname "$0")"; set -e; F=0.4; mkdir -p v; O="launch moon sun mars jupiter saturn neptune cockpit cliffs whirlpool gallery conjunction results"
for s in $O; do ls out/$s/*.jpg >/dev/null; [ -f v/$s.mp4 ] || ffmpeg -y -loglevel error -framerate 30 -i out/$s/%05d.jpg -vf format=yuv420p -c:v libx264 -preset veryfast -crf 12 v/$s.mp4; done
for i in 1 2 3; do ffmpeg -y -loglevel error -loop 1 -framerate 30 -t 4.4 -i card$i.png -vf format=yuv420p -c:v libx264 -preset veryfast -crf 12 v/card$i.mp4; done
python3 - <<'P'
import subprocess
o="launch moon sun mars jupiter saturn neptune cockpit cliffs whirlpool gallery conjunction results card1 card2 card3".split(); F=.4
d=[float(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',f'v/{s}.mp4'])) for s in o]
f,p,t=[],'[0:v]',d[0]
for i in range(1,len(o)):
    f.append(f"{p}[{i}:v]xfade=transition=fade:duration={F}:offset={t-F:.3f}[x{i}]"); p=f'[x{i}]'; t+=d[i]-F
f.append(f"{p}fade=t=in:st=0:d=0.5,fade=t=out:st={t-.6:.3f}:d=0.6,format=yuv420p[v]")
a=['ffmpeg','-y','-loglevel','error']+sum([['-i',f'v/{s}.mp4'] for s in o],[])+['-filter_complex',';'.join(f),'-map','[v]','-c:v','libx264','-preset','medium','-crf','26','-maxrate','6M','-bufsize','12M','-movflags','+faststart','-r','30','demo.mp4']
subprocess.check_call(a); print('length',round(t,2))
P
ls -la demo.mp4
