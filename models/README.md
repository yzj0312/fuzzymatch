### Models and configurations:
| Dataset | Model | Configuration |
| --- | --- | --- |
| PU-GAN | BaselinePU in [models/baseline.py](./baseline.py) | [pugan_args.py](../cfgs/upsampling/pugan_args.py) |
| PU-GAN original setting | BaselinePUOriginal in [models/baseline.py](./baseline.py) | [pugan_paper_args.py](../cfgs/upsampling/pugan_paper_args.py) |
| PU1K | BaselinePU in [models/baseline.py](./baseline.py) | [pu1k_args.py](../cfgs/upsampling/pu1k_args.py) |

The baseline implementation is retained for controlled comparisons. The independent fuzzy-matching model is defined in [fuzzy_match_pu.py](./fuzzy_match_pu.py).

 \* indicates the original settings used in our paper
