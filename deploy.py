import json, subprocess as sp
from pathlib import Path
k=['kubectl','-n','pipeline-east4-d2']
name='raycluster/xds-cluster-kuberay'
obj=json.loads(sp.check_output(k+['get',name,'-o','json']))
tag=Path('IMAGE').read_text().strip()
dest='/mnt/mtp/sfs/n30008093/hidden-states'
env=[dict(name='VLLM_HS_DIR',value=dest),dict(name='VLLM_HS_LAYERS',value='36,37,38,40')]
vol=dict(name='hs-sfs',hostPath=dict(path=dest,type='Directory'))
mount=dict(name='hs-sfs',mountPath=dest)
ops=[]
undo=[]
for i,g in enumerate(obj['spec']['workerGroupSpecs']):
    if g['groupName'] not in ['taskExecutorGroup2prefill1','taskExecutorGroup2prefill2','taskExecutorGroup2decode1']:continue
    assert g['maxReplicas']==0
    spec=g['template']['spec']
    assert spec['nodeSelector']=={'pipeline-east4-d2':'true'}
    c=spec['containers'][0]
    p=f'/spec/workerGroupSpecs/{i}/template/spec'
    for key,v,arr in [('/volumes',vol,spec['volumes']),('/containers/0/volumeMounts',mount,c['volumeMounts'])]+[('/containers/0/env',e,c['env']) for e in env]:
        assert not any(x['name']==v['name'] for x in arr)
        ops.append(dict(op='add',path=p+key+'/-',value=v))
        undo.insert(0,dict(op='remove',path=p+key+'/'+str(len(arr))))
        undo.insert(0,dict(op='test',path=p+key+'/'+str(len(arr)),value=v))
        arr.append(v)
    field=p+'/containers/0/image'
    ops.extend([dict(op='test',path=field,value=c['image']),dict(op='replace',path=field,value=tag)])
    undo.extend([dict(op='test',path=field,value=tag),dict(op='replace',path=field,value=c['image'])])
assert len(ops)==18
check="""import tempfile,os,xds_hs
from pathlib import Path
import torch
from safetensors.torch import save_file,load_file
assert os.environ['VLLM_HS_LAYERS']=='36,37,38,40'
with tempfile.TemporaryDirectory(dir=os.environ['VLLM_HS_DIR']) as t:
 p=str(Path(t)/'check.safetensors')
 save_file({'layer_ids':torch.tensor([36,37,38,40])},p)
 print(load_file(p),xds_hs.__file__,flush=True)
"""
pod=dict(apiVersion='v1',kind='Pod',metadata=dict(name='hs-sfs-check-35'),spec=dict(nodeName='192.168.31.35',restartPolicy='Never',automountServiceAccountToken=False,securityContext=dict(runAsUser=0,runAsGroup=0),volumes=[vol],containers=[dict(name='check',image=tag,imagePullPolicy='Never',command=['python3','-c',check],env=env,volumeMounts=[mount])]))
for f,x in [('check.json',pod),('deploy.json',ops),('rollback.json',undo)]:Path(f).write_text(json.dumps(x,indent=2))
sp.run(k+['patch',name,'--type=json','--patch-file=deploy.json','--dry-run=server'],check=True)
