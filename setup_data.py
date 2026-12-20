"""Generate reproducible synthetic data and build resumable caches."""
import os, sys, json, subprocess
import docpipe as D
os.makedirs(D.BUCKET,exist_ok=True)
def run(*args): subprocess.run([sys.executable,*args],check=True)
for split,n,start in [('val',50,0),('test_a',75,0),('test_b',75,5000),('val_x',5,0),('test_x',20,0)]:
    path=os.path.join(D.BUCKET,split+'.json')
    if not os.path.exists(path): run('gen_data.py',D.BUCKET,split,str(n),str(start))
with open(os.path.join(D.BUCKET,'test.json'),'w') as f:
    rows=[]
    for s in ['test_a','test_b']:
        with open(os.path.join(D.BUCKET,s+'.json')) as g: rows.extend(json.load(g))
    json.dump(rows,f)
while 'thumb' not in D.train_models(): pass
for s in ['val','val_x','test','test_x']:
    while not D.build_cache(s): pass
print('Setup complete. Run python run_eval.py')
