from pathlib import Path
import json, statistics
folder=Path(__file__).resolve().parent
results={}
for path in sorted(folder.glob('*.csv')):
    runs={}
    for line in path.read_text().splitlines():
        values=line.split(',')
        if values[0]=='RUN' and int(values[6])>=0:
            run=int(values[6]);runs[run]={'kind':values[1],'width':int(values[2]),'height':int(values[3]),'channels':int(values[4]),'iterations':int(values[5]),'wall_ms':float(values[7]),'cpu_ms':float(values[8]),'phases':{}}
        elif values[0]=='PHASE' and int(values[1]) in runs:
            runs[int(values[1])]['phases'][values[2]]={'ms':float(values[3]),'calls':int(values[4])}
        elif values[0]=='CACHE' and int(values[1]) in runs:
            runs[int(values[1])].update(kernels=int(values[2]),max_kernel=int(values[3]),mean_taps=float(values[4]),peak_working_set_bytes=int(values[5]))
            if len(values)>=8:runs[int(values[1])].update(detected_stars=int(values[6]),retained_stars=int(values[7]))
        elif values[0]=='CHECKSUM' and int(values[1]) in runs:
            runs[int(values[1])]['checksum']=int(values[2])
    if runs:
        samples=list(runs.values());representative=sorted(samples,key=lambda r:r['wall_ms'])[len(samples)//2]
        results[path.stem]={'samples':samples,'median_wall_ms':statistics.median(r['wall_ms'] for r in samples),'min_wall_ms':min(r['wall_ms'] for r in samples),'max_wall_ms':max(r['wall_ms'] for r in samples),'representative':representative}
(folder/'summary.json').write_text(json.dumps(results,indent=2)+'\n')
for name,result in results.items():
    r=result['representative'];p=r['phases'];ms=lambda key:p.get(key,{}).get('ms',0)
    print(name, 'wall_s',round(result['median_wall_ms']/1000,3),'cache_s',round(ms('psf_cache')/1000,3),'H_s',round(ms('forward_H')/1000,3),'HT_s',round(ms('transpose_HT')/1000,3),'fit_s',round(ms('moment_fit')/1000,3),'kernels',r.get('kernels'),'peak_GiB',round(r.get('peak_working_set_bytes',0)/2**30,3),'stars',r.get('detected_stars'),r.get('retained_stars'))
