from itertools import combinations, product
from pathlib import Path
import argparse,copy,csv,json
import numpy as np
import torch
from torch import nn
from .data import load,split_ids
from .model import Siamese


def pairs(ids,writer,label):
    rng=np.random.default_rng(42)
    rows=[]
    for w in np.unique(writer[ids]):
        subset=ids[writer[ids]==w]
        genuine=subset[label[subset]==0]
        forged=subset[label[subset]==1]
        positive=list(combinations(genuine,2))
        negative=list(product(genuine,forged))
        rows.extend((i,j,1) for i,j in positive)
        rows.extend((*negative[k],0) for k in rng.choice(len(negative),len(positive),replace=False))
    return torch.tensor(rows,dtype=torch.long)


def scores(net,x,p):
    net.eval()
    with torch.inference_mode():
        ids,inv=torch.unique(p[:,:2],return_inverse=True)
        z=torch.cat([net.encoder(x[idx]) for idx in ids.split(64)])
        return net.compare(z[inv[:,0]],z[inv[:,1]]).sigmoid()


def metrics(p,s,threshold):
    tn,fp,fn,tp=torch.bincount(2*p[:,2]+(s>=threshold).long(),minlength=4).tolist()
    return dict(accuracy=(tn+tp)/len(s),tp=tp,tn=tn,fp=fp,fn=fn,
                false_accept=fp/(fp+tn),false_reject=fn/(fn+tp),f1=2*tp/(2*tp+fp+fn))


def main(out):
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    data,y,w,_,groups=load()
    x=torch.from_numpy(data).float()[:,None]/255
    train,val,test=[pairs(groups[k],w,y) for k in ('train','validation','test')]
    net=Siamese()
    opt=torch.optim.AdamW(net.parameters(),lr=.0015)
    loss=nn.BCEWithLogitsLoss()
    best=-1
    history=[]
    for epoch in range(1,19):
        net.train()
        # Sample a fresh subset without replacement each epoch.
        for idx in torch.randperm(len(train))[:3072].split(64):
            a,b,t=train[idx].T
            opt.zero_grad(set_to_none=True)
            objective=loss(net(x[a],x[b]),t.float())
            objective.backward()
            opt.step()
        s=scores(net,x,val)
        accuracy,_,threshold=max((metrics(val,s,t/100)['accuracy'],-abs(t-50),t/100)
                                 for t in range(10,91,2))
        history.append(dict(epoch=epoch,threshold=threshold,validation=accuracy))
        if accuracy>best:
            state=copy.deepcopy(net.state_dict())
            best,choice=accuracy,history[-1]
        print(epoch,round(accuracy,4),threshold,flush=True)
    net.load_state_dict(state)
    pred=scores(net,x,test)
    report=dict(seed=42,split=split_ids(),pairs=[len(train),len(val),len(test)],
                chosen=choice,test=metrics(test,pred,choice['threshold']),history=history)
    out.mkdir(parents=True,exist_ok=True)
    torch.save(state,out/'model.pt')
    (out/'metrics.json').write_text(json.dumps(report,indent=2))
    with (out/'test.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['reference','candidate','genuine_pair','score'])
        writer.writerows([*row,p] for row,p in zip(test.tolist(),pred.tolist()))
    print(report['chosen'],report['test'])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=Path('runs/local'))
    main(parser.parse_args().out)
