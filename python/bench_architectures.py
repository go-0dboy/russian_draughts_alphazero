"""Fresh-network architecture screen on one frozen self-play replay.

Equal sample/update budgets and game-level validation; candidate research
checkpoints are isolated, never published as RDNN or promoted.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from research_model import DEFAULT_MODELS, SPECS, fresh
from replay_split import split_shards
from replay_legal import validate_replay
from torch_dataset import collate_training_vector
from train import (expand_inputs, shard_info, replay_manifest, split_manifest, make_dataset,
                   move_batch, policy_loss, policy_top1_counts, value_classes, atomic_torch_save)
from bench_precision import make_batches, timed, sync


def loader(ds, indices, args, seed):
    selected = Subset(ds, indices) if indices is not None else ds
    return DataLoader(selected,batch_size=args.batch_size,shuffle=False,
                      num_workers=args.workers,pin_memory=str(args.device).startswith("cuda"),
                      collate_fn=collate_training_vector,
                      generator=torch.Generator().manual_seed(seed))


def train_epoch(model, optimizer, dataset, indices, args, seed):
    device = torch.device(args.device)
    model.train()
    value_sum = policy_sum = 0.0
    count = policy_count = steps = 0
    sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    for b in loader(dataset, indices, args, seed):
        states, values, owners, fr, to, cap, meta, visits, valid = move_batch(b,device)
        wdl, logits = model(states,owners,fr,to,cap,meta)
        vloss = F.cross_entropy(wdl,value_classes(values))
        ploss = policy_loss(logits,visits,owners,valid)
        loss = vloss+ploss
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite training loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.0,error_if_nonfinite=True)
        optimizer.step()
        n = len(values)
        npolicy = int(valid.sum().item())
        count += n
        policy_count += npolicy
        steps += 1
        value_sum += float(vloss.detach())*n
        policy_sum += float(ploss.detach())*npolicy
    sync(device)
    seconds = time.perf_counter()-started
    if count != len(indices) or steps != math.ceil(count/args.batch_size):
        raise RuntimeError("training budget mismatch")
    vavg,pavg = value_sum/count,policy_sum/max(1,policy_count)
    row = dict(samples=count,steps=steps,seconds=seconds,samples_sec=count/seconds,
               value_loss=vavg,policy_loss=pavg,loss=vavg+pavg,policy_samples=policy_count)
    if device.type == "cuda":
        row.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                   peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
    return row


def validation(model, dataset, args, seed):
    device = torch.device(args.device)
    model.eval()
    totals = dict(samples=0, policy_samples=0, nonforced_samples=0,
                  value_loss=0.0, policy_loss=0.0, value_correct=0,
                  policy_correct=0, nonforced_correct=0, nonforced_ce=0.0,
                  nonforced_entropy=0.0, wdl_brier=0.0)
    # Confidence calibration of predicted WDL class probabilities.
    bin_count = torch.zeros(10,dtype=torch.float64,device=device)
    bin_conf = bin_count.clone()
    bin_correct = bin_count.clone()
    sync(device)
    started = time.perf_counter()
    with torch.inference_mode():
        for b in loader(dataset,None,args,seed):
            states, values, owners, fr, to, cap, meta, visits, valid = move_batch(b,device)
            targets = value_classes(values)
            w, logits = model(states,owners,fr,to,cap,meta)
            probs = w.softmax(1)
            n = len(values)
            sums = torch.zeros(n,dtype=visits.dtype,device=device)
            sums.scatter_add_(0,owners,visits)
            valid = valid & (sums > 0)
            counts = torch.bincount(owners,minlength=n)
            nf = valid & (counts > 1)
            npol, nnf = int(valid.sum().item()), int(nf.sum().item())
            vloss = F.cross_entropy(w,targets)
            ploss = policy_loss(logits,visits,owners,valid)
            nfce = policy_loss(logits,visits,owners,nf)
            target = visits/sums.index_select(0,owners).clamp_min(1.0)
            entropy_per = torch.zeros(n,device=device)
            entropy_per.scatter_add_(0,owners,-target*target.clamp_min(1e-30).log())
            correct, pol_count = policy_top1_counts(logits,visits,owners,valid)
            correct_nf,nf_count = policy_top1_counts(logits,visits,owners,nf)
            if pol_count != npol or nf_count != nnf:
                raise RuntimeError("policy metric denominator mismatch")
            confidence,predicted = probs.max(1)
            good = (predicted==targets)
            bins = (confidence*10).long().clamp_max(9)
            bin_count.scatter_add_(0,bins,torch.ones_like(confidence,dtype=torch.float64))
            bin_conf.scatter_add_(0,bins,confidence.double())
            bin_correct.scatter_add_(0,bins,good.double())
            totals["samples"] += n
            totals["policy_samples"] += npol
            totals["nonforced_samples"] += nnf
            totals["value_loss"] += float(vloss)*n
            totals["policy_loss"] += float(ploss)*npol
            totals["value_correct"] += int(good.sum())
            totals["policy_correct"] += correct
            totals["nonforced_correct"] += correct_nf
            totals["nonforced_ce"] += float(nfce)*nnf
            totals["nonforced_entropy"] += float((entropy_per*nf).sum())
            totals["wdl_brier"] += float((probs-F.one_hot(targets,3)).square().sum())
    sync(device)
    n = totals["samples"]
    if n != len(dataset) or n == 0:
        raise RuntimeError("validation sample mismatch")
    m,k = max(1,totals["policy_samples"]),max(1,totals["nonforced_samples"])
    vl,pl = totals["value_loss"]/n,totals["policy_loss"]/m
    ce,entropy = totals["nonforced_ce"]/k,totals["nonforced_entropy"]/k
    if ce-entropy < -1e-5:
        raise RuntimeError("negative validation KL beyond roundoff")
    row = dict(samples=n,policy_samples=totals["policy_samples"],nonforced_samples=totals["nonforced_samples"],
               seconds=time.perf_counter()-started,loss=vl+pl,value_loss=vl,policy_loss=pl,
               value_acc=totals["value_correct"]/n,policy_top1=totals["policy_correct"]/m,
               nonforced_policy_top1=totals["nonforced_correct"]/k,
               nonforced_policy_ce=ce,nonforced_target_entropy=entropy,
               nonforced_policy_kl=max(0.0,ce-entropy),wdl_brier=totals["wdl_brier"]/n,
               wdl_confidence_ece=float((bin_conf-bin_correct).abs().sum()/n))
    if not all(math.isfinite(v) for v in row.values()):
        raise RuntimeError("nonfinite validation")
    return row


def run_architecture(args, name, seed, train_info, val_info, draws, probe_batches, replay_sha):
    device = torch.device(args.device)
    started = time.perf_counter()
    model = fresh(name,seed).to(device)
    blocks,channels,se=SPECS[name]
    optimizer = torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-4)
    ds,vs = make_dataset(train_info,32),make_dataset(val_info,32)
    row = dict(architecture=name,blocks=blocks,channels=channels,se=se,seed=seed,
               parameters=sum(p.numel() for p in model.parameters()),epochs=[])
    try:
        row["initial_validation"] = validation(model,vs,args,seed)
        for i,indices in enumerate(draws,1):
            t = train_epoch(model,optimizer,ds,indices,args,seed*1009+i)
            v = validation(model,vs,args,seed*1009+i)
            epoch = dict(epoch=i,train=t,validation=v,
                         indices_sha256=hashlib.sha256(torch.tensor(indices,dtype=torch.int64).numpy().tobytes()).hexdigest())
            row["epochs"].append(epoch)
            print(json.dumps(dict(architecture=name,seed=seed,**epoch)),flush=True)
        if not all(torch.isfinite(q).all().item() for q in model.parameters()):
            raise RuntimeError("nonfinite trained weights")
        row["training_samples"] = sum(x["train"]["samples"] for x in row["epochs"])
        row["training_steps"] = sum(x["train"]["steps"] for x in row["epochs"])
        row["training_seconds"] = sum(x["train"]["seconds"] for x in row["epochs"])
        row["training_samples_sec"] = row["training_samples"]/row["training_seconds"]
        row["validation_seconds"] = row["initial_validation"]["seconds"]+sum(x["validation"]["seconds"] for x in row["epochs"])
        row["final_validation"] = row["epochs"][-1]["validation"]
        row["train_val_wall_seconds"] = time.perf_counter()-started
        # Wall-clock projection only: resident inference omits IPC and MCTS.
        # Do not keep training gradients or optimizer state in its memory peak.
        optimizer.zero_grad(set_to_none=True)
        del optimizer
        ds.close();vs.close()
        if device.type=="cuda":
            torch.cuda.empty_cache()
        model.eval()
        def infer(tensors):
            states,_,owners,fr,to,cap,meta,_,_=tensors
            w,p=model(states,owners,fr,to,cap,meta)
            return w.softmax(1),p
        with torch.inference_mode():
            row["resident_inference"] = timed(device,probe_batches,infer,args.inference_steps,args.inference_warmup)
        if args.weights_dir is not None:
            # Final equal-budget checkpoint, not best validation selection.
            # Deliberately not production checkpoint schema or RDNN.
            args.weights_dir.mkdir(parents=True,exist_ok=True)
            file = args.weights_dir/f"{name}-seed{seed}.pt"
            state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            atomic_torch_save(dict(format="architecture-research-v1",architecture=name,seed=seed,
                                   replay_sha256=replay_sha,training_samples=row["training_samples"],
                                   training_steps=row["training_steps"],validation=row["final_validation"],
                                   indices_sha256=[x["indices_sha256"] for x in row["epochs"]],
                                   model=state),file)
            row["research_weights"] = file.name
            row["research_weights_sha256"] = hashlib.sha256(file.read_bytes()).hexdigest()
        return row
    finally:
        ds.close();vs.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("replay",nargs="+")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--weights-dir",type=Path)
    p.add_argument("--architectures",nargs="+",choices=list(SPECS),default=list(DEFAULT_MODELS))
    p.add_argument("--device",default="cuda")
    p.add_argument("--batch-size",type=int,default=256)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--epochs",type=int,default=3)
    p.add_argument("--samples-per-epoch",type=int,default=0,help="0=whole fixed train split")
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--seed",type=int,default=20261236)
    p.add_argument("--lr",type=float,default=1e-3)
    p.add_argument("--probe-batches",type=int,default=4)
    p.add_argument("--inference-steps",type=int,default=120)
    p.add_argument("--inference-warmup",type=int,default=8)
    args=p.parse_args()
    if (min(args.batch_size,args.epochs,args.repeats,args.probe_batches,args.inference_steps,args.inference_warmup)<=0
            or min(args.workers,args.samples_per_epoch)<0 or not math.isfinite(args.lr) or args.lr<=0
            or len(set(args.architectures))!=len(args.architectures)):
        p.error("invalid architecture experiment settings")
    device=torch.device(args.device)
    if device.type=="cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable")
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False
    paths=expand_inputs(args.replay)
    validate_replay(paths)
    info=shard_info(paths,0,0)
    train,val=split_shards(info,0.10,20260922)
    n=sum(x[1] for x in train)
    nv=sum(x[1] for x in val)
    count=args.samples_per_epoch or n
    probe_count=args.batch_size*args.probe_batches
    if count>n or probe_count>n or nv==0:
        raise RuntimeError("insufficient fixed train/validation replay")
    replay_sha=hashlib.sha256(json.dumps(replay_manifest(info)).encode()).hexdigest()
    probe_indices=torch.randperm(n,generator=torch.Generator().manual_seed(30719))[:probe_count]
    probe=make_batches(train,probe_indices.tolist(),args.batch_size,device)
    config=dict(architectures=args.architectures,epochs=args.epochs,batch_size=args.batch_size,
                workers=args.workers,lr=args.lr,repeats=args.repeats,seed=args.seed,
                samples_per_epoch=count,train_samples=n,val_samples=nv,train_shards=len(train),val_shards=len(val),
                replay_sha256=replay_sha,train_split_sha256=hashlib.sha256(json.dumps(split_manifest(train)).encode()).hexdigest(),
                val_split_sha256=hashlib.sha256(json.dumps(split_manifest(val)).encode()).hexdigest(),
                probe_indices_sha256=hashlib.sha256(probe_indices.numpy().tobytes()).hexdigest(),
                probe_batches=args.probe_batches,inference_steps=args.inference_steps,
                initialization="fresh; SE gate initially identity against matching plain base",
                precision="fp32-nchw",device=str(device),torch_version=torch.__version__,
                gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else None)
    report=dict(config=config,runs=[])
    for i in range(args.repeats):
        seed=args.seed+i
        draws=[torch.randperm(n,generator=torch.Generator().manual_seed(seed*1009+e))[:count].tolist()
               for e in range(1,args.epochs+1)]
        names=args.architectures[i%len(args.architectures):]+args.architectures[:i%len(args.architectures)]
        for name in names:
            if device.type=="cuda":
                torch.cuda.empty_cache()
            row=run_architecture(args,name,seed,train,val,draws,probe,replay_sha)
            report["runs"].append(row)
            args.output.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
