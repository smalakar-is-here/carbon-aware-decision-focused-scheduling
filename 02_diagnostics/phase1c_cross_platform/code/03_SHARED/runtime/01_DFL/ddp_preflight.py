#!/usr/bin/env python3
"""DDP environment handshake only — no training."""
import os,sys,torch,torch.distributed as dist

def main():
 if 'RANK' not in os.environ:
  print({'mode':'single_process_engineering','gpu_count':torch.cuda.device_count(),'training':False});return
 backend='nccl' if torch.cuda.is_available() else 'gloo';dist.init_process_group(backend=backend);rank=dist.get_rank();world=dist.get_world_size();device=rank%max(1,torch.cuda.device_count());
 if torch.cuda.is_available():torch.cuda.set_device(device)
 x=torch.tensor([rank+1.0],device=('cuda' if torch.cuda.is_available() else 'cpu'));dist.all_reduce(x);print({'rank':rank,'world_size':world,'all_reduce_sum':float(x.item()),'training':False});dist.barrier();dist.destroy_process_group()
if __name__=='__main__':main()
