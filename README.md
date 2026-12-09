<div align='center'>
<h1>Fuzzy-Matching Point Cloud Upsampling</h1>
</div>

![example](./vis.png) 

## Environment setup

The CUDA extensions require Linux, an NVIDIA GPU, a compatible driver, and a local CUDA Toolkit. This modern environment is a recommended starting point. The project has not yet been fully built or trained with this stack.

| Component | Version |
| --- | --- |
| OS | Ubuntu 22.04 x86_64 |
| Python | 3.12 |
| PyTorch | 2.14.1, CUDA 12.6 build |
| Local CUDA Toolkit | 12.6 |
| GCC / G++ | 11.x |
| NumPy | 1.26.4 |
| SciPy | 1.14.1 |
| scikit-learn | 1.5.2 |
| Open3D | 0.19.0 |
| einops | 0.8.0 |
| h5py | 3.12.1 |
| matplotlib | 3.9.2 |
| tqdm | 4.67.1 |

PyTorch's current package matrix provides Python 3.11+ and CUDA builds, and Open3D 0.19 supports Python 3.12. The local CUDA Toolkit is needed to compile the repository's extensions even though the PyTorch wheel includes its CUDA runtime. See the [PyTorch installation matrix](https://pytorch.org/get-started/previous-versions/), [Open3D 0.19 installation guide](https://www.open3d.org/docs/release/getting_started.html), and [CUDA 12.6 Linux compiler compatibility guide](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-installation-guide-linux/).

Create and activate an isolated Python environment, then install PyTorch:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
```

Install the remaining Python dependencies:

```bash
python -m pip install numpy==1.26.4 scipy==1.14.1 scikit-learn==1.5.2 open3d==0.19.0 einops==0.8.0 h5py==3.12.1 matplotlib==3.9.2 tqdm==4.67.1 ninja
```

Install CUDA Toolkit 12.6 on the host and expose it before compiling. Adjust the path if CUDA is installed elsewhere:

```bash
export CUDA_HOME=/usr/local/cuda-12.6
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
nvcc --version
```

Compile the Chamfer and point-operations extensions from the repository root:

```bash
cd models/Chamfer3D
python setup.py install
cd ../pointops
python setup.py install
cd ../..
```

Check the environment, compiled extensions, and fuzzy-model training forward:

```bash
python -c "import torch, open3d, sklearn, h5py, einops; print('torch', torch.__version__, 'CUDA', torch.version.cuda, 'available', torch.cuda.is_available())"
python -c "import chamfer_3D, pointops_cuda; print('CUDA extensions imported')"
python -c "import torch; from models.fuzzy_match_pu import FuzzyMatchPU; model=FuzzyMatchPU().cuda(); x=torch.randn(2,3,256,device='cuda'); gt=torch.randn(2,3,1024,device='cuda'); y,loss=model(x,gt); print('output', tuple(y.shape), 'auxiliary loss', float(loss))"
```

The old `THCState` declarations have been removed from pointops because they are unused and the THC headers are not present in modern PyTorch. The CUDA extensions still need a successful local build before training. See the [PyTorch C++/CUDA extension documentation](https://docs.pytorch.org/docs/stable/cpp_extension.html).

The `fuzzy` model is independent of the retained baseline architecture. The baseline remains available for controlled comparisons.

## Data preparation

Datasets can be download from here:

| original PU-GAN | PU1K | pre-processed PU-GAN |
|:-------------:|:---------------:|:-------------:| 
|  [here](https://github.com/liruihui/PU-GAN) | [here](https://github.com/guochengqian/PU-GCN) | [Google Drive](https://drive.google.com/drive/folders/14Rd1jaRvGQHJAWM7q_FgJiL9U8_M30qf?usp=drive_link)  |


* We provide a pre-processed PU-GAN testing set with multiple resolutions of GT point clouds.
* If you want to generate testing point clouds from mesh files by youself, please refer to [here](https://github.com/yunhe20/Grad-PU).

After data preparation, the overall directory structure should be:
```
│data/
├──PU-GAN/
│   ├──train/
│   ├──test/
│   │   ├──pugan_4x
│   │   ├──pugan_16x
│   │   ├──arbitrary_scale
│   │   ├──.......
├──PU1K/
│   ├──train/
│   ├──test/
```

## Training

Train the independent fuzzy-matching model on PU-GAN or PU1K:
```
python train.py --dataset pugan --model fuzzy
```
or
```
python train.py --dataset pu1k --model fuzzy
```

Train the retained baseline for comparison:
```
python train.py --dataset pugan --model baseline
```
or
```
python train.py --dataset pu1k --model baseline
```
Results will be saved under ./output


##  Testing & Evaluation

We provide several pre-trained weights:

| dataset  | weight | config | 
| --- | --- | --- |
|PU-GAN |  [Google Drive](https://drive.google.com/drive/folders/1Iv2pPePqDXRSiDalrFiDDtJ4WiseCdhZ?usp=drive_link)| [here](https://github.com/EasyRy/RepKPU/blob/main/cfgs/upsampling/pugan_args.py)|
|PU1K | [Google Drive](https://drive.google.com/drive/folders/1IPQJdiwGMSympYFqrnRIhFVTh096vEQc?usp=drive_link)| [here](https://github.com/EasyRy/RepKPU/blob/main/cfgs/upsampling/pu1k_args.py)|
|PU-GAN * |  [Google Drive](https://drive.google.com/drive/folders/1ovbv8edja9o8900bQtb2Md7jEXt4LorL?usp=drive_link)| [here](https://github.com/EasyRy/RepKPU/blob/main/cfgs/upsampling/pugan_paper_args.py)|

\* indicates the origin model used in our paper

#### Testing example:
```
# Test a trained fuzzy model on PU-GAN 4x data
python test.py --dataset pugan --model fuzzy --input_dir ./data/PU-GAN/test/pugan_4x/input --gt_dir ./data/PU-GAN/test/pugan_4x/gt --ckpt ./output/replace-with-run-id/ckpt/ckpt-best.pth --r 4 --save_dir ./result/fuzzy_pugan_4x

# 4X upsampling on PU-GAN dataset
python test.py --dataset pugan --input_dir ./data/PU-GAN/test/pugan_4x/input --gt_dir ./data/PU-GAN/test/pugan_4x/gt --ckpt ./pretrain/pugan_best.pth  --r 4 --save_dir ./result/pugan_4x

# 16X upsampling on PU-GAN dataset
python test.py --dataset pugan --input_dir ./data/PU-GAN/test/pugan_16x/input --gt_dir ./data/PU-GAN/test/pugan_16x/gt --ckpt ./pretrain/pugan_best.pth  --r 16 --save_dir ./result/pugan_16x

# 4X upsampling on PU1K dataset
python test.py --dataset pu1k --input_dir ./data/PU1K/test/input_2048/input_2048/ --gt_dir ./data/PU1K/test/input_2048/gt_8192/ --ckpt ./pretrain/pu1k_best.pth  --r 4 --save_dir ./result/pu1k_4x

# arbitrary-scale upsampling on PU-GAN dataset, take 19x for example
python test.py --dataset pugan --input_dir ./data/PU-GAN/test/arbitrary_scale/19x/input --gt_dir ./data/PU-GAN/test/arbitrary_scale/19x/gt --ckpt ./pretrain/pugan_best.pth  --r 19 --save_dir ./result/pugan_19x --flexible
```
* Don't miss "--flexible" for arbitrary-scale upsampling.
* If you want to use our original model, please use "--o", like:
```
python test.py --dataset pugan --input_dir ./data/PU-GAN/test/pugan_4x/input --gt_dir ./data/PU-GAN/test/pugan_4x/gt --ckpt ./pretrain/pugan_o_best.pth  --r 4 --save_dir ./result/pugan_4x --o
```
* You can use our code to get CD value. To calculate HD and P2F value, please refer to [here](https://github.com/guochengqian/PU-GCN). 

#### Surface reconstruction:
```
python surf_recon.py --file_path xxx.xyz --save_path xxx.obj
```
* [Here](https://drive.google.com/drive/folders/1F62lEPTdMkv99v_1NAD78xvvIVzVhhg5?usp=drive_link), we provide an example point cloud and reconstructed result.
## Acknowledgements
This repo is heavily based on [KPConv](https://github.com/HuguesTHOMAS/KPConv-PyTorch), [Grad-PU](https://github.com/yunhe20/Grad-PU/), [PU-GCN](https://github.com/guochengqian/PU-GCN), [PU-GAN](https://github.com/liruihui/PU-GAN). Thanks for their great work!

## Citation
```
@inproceedings{rong2024repkpu,
  title={RepKPU: Point Cloud Upsampling with Kernel Point Representation and Deformation},
  author={Rong, Yi and Zhou, Haoran and Xia, Kang and Mei, Cheng and Wang, Jiahao and Lu, Tong},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={21050--21060},
  year={2024}
}
```
