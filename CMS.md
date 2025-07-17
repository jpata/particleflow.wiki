## Public results in CMS

- EPS 2025:
  - CERN-CMS-DP-2025-033: https://cds.cern.ch/record/2937578
- ACAT 2022:
  - CERN-CMS-DP-2022-061: http://cds.cern.ch/record/2842375
- ACAT 2021:
  - J. Phys. Conf. Ser. 2438 012100: http://dx.doi.org/10.1088/1742-6596/2438/1/012100
  - CERN-CMS-DP-2021-030: https://cds.cern.ch/record/2792320

## MLPF validation

The PF and MLPF NANO from CMSSW can be found at
```
gfal-ls root://xrootd.hep.kbfi.ee:1094//store/user/jpata/mlpf/results/CMSSW_15_0_5_mlpf_v2.5.0_p01_f8ae2f
```

## Code setup in CMSSW

The following should work on lxplus:
```
#ensure proxy is set
voms-proxy-init -voms cms -valid 192:00
voms-proxy-info

#Initialize EL8
cmssw-el8

export SCRAM_ARCH=el8_amd64_gcc12
cmsrel CMSSW_15_0_5
cd CMSSW_15_0_5/src
cmsenv
git cms-init
cd src
git checkout CMSSW_15_0_5
git checkout -b my_dev_branch
git cms-merge-topic jpata:pfanalysis_caloparticle_CMSSW_15_0_5_debug_withpu_pft_25_001_approval_v1

#compile
scram b -j4

#download the latest MLPF model
mkdir -p https://huggingface.co/jpata/particleflow/resolve/main/cms/v2.5.0/pyg-cms_20250517_232752_544969/checkpoints/mlpf_5M_attn2x3x256_bm5_relu_checkpoint8_pudisc_1xa100_fp32_fused.onnx -O RecoParticleFlow/PFProducer/data/mlpf/mlpf_5M_attn2x3x256_bm5_relu_checkpoint8_pudisc_1xa100_fp32_fused_20250527.onnx

# must be c08dc59eef90dd6eac32acf43daaabdc
md5sum RecoParticleFlow/PFProducer/data/mlpf/mlpf_5M_attn2x3x256_bm5_relu_checkpoint20_pudisc_1xa100_fp32_fused_20250510.onnx 
b3a42fdf86f021a640b22666986596a7  RecoParticleFlow/PFProducer/data/mlpf/mlpf_5M_attn2x3x256_bm5_relu_checkpoint8_pudisc_1xa100_fp32_fused_20250527.onnx

```

## Running MLPF in CMSSW

### PF validation
We use the following datasets for rerunning reconstruction and PF (to be updated):
```
QCD_PU: /RelValQCD_FlatPt_15_3000HS_14/CMSSW_14_1_0-140X_mcRun3_2024_realistic_v21_STD_ReHLT_2024_PU-v1/GEN-SIM-DIGI-RAW
QCD_noPU: /RelValQCD_FlatPt_15_3000HS_14/CMSSW_14_1_0-140X_mcRun3_2024_realistic_v21_STD_Recycled_2024_noPU-v2/GEN-SIM-DIGI-RAW
TTbar_PU: /RelValTTbar_14TeV/CMSSW_14_1_0-140X_mcRun3_2024_realistic_v21_STD_ReHLT_2024_PU-v1/GEN-SIM-DIGI-RAW
TTbar_noPU: /RelValTTbar_14TeV/CMSSW_14_1_0-140X_mcRun3_2024_realistic_v21_STD_Recycled_2024_noPU-v2/GEN-SIM-DIGI-RAW
JetMET0: /JetMET0/Run2024B-v1/RAW, /JetMET0/Run2024C-v1/RAW
```
Since we need to rerun reconstruction, the datasets need to be in the GEN-SIM-DIGI-RAW (or RAW for data) tier.
Currently, only RelVal datasets are available at this tier.
These datasets have been copied to disk at T2_EE_Estonia to ensure access.

#### MINIAOD with PF and MLPF
The PF validation workflows can be run using the scripts in
```
cd particleflow

#the number 1 signifies the row index (filename) in the input file to process
#mlpfpu corresponds to MLPF with built-in PU subtraction, pf corresponds to standard PF
./scripts/cmssw/validation_job.sh False mlpfpu scripts/cmssw/qcd_pu.txt QCD_PU 1
./scripts/cmssw/validation_job.sh False pf scripts/cmssw/qcd_pu.txt QCD_PU 1
```

The MINIAOD output will be in `$CMSSW_BASE/out/QCD_PU_mlpfpu` and `$CMSSW_BASE/out/QCD_PU_pf`.

## Generating MLPF training samples

If you want to regenerate ML training samples from scratch with CMSSW, check the scripts
```
mlpf/data_cms/genjob_nopu.sh
mlpf/data_cms/genjob_pu55to75.sh
```

## pytorch training

Copy the datasets from EOS:
```
rsync -r --progress lxplus.cern.ch:/eos/user/j/jpata/mlpf/tensorflow_datasets/cms ./tensorflow_datasets
```

Download the pytorch distribution:
```
wget https://jpata.web.cern.ch/jpata/pytorch.simg:2024-12-03
```

On a machine with a single GPU, the following is a quick test of the training workflow
```
singularity exec --env CUDA_VISIBLE_DEVICES=0 -B /scratch/persistent --nv \
    --env PYTHONPATH=`pwd` \
    --env KERAS_BACKEND=torch \
    pytorch.simg python3.10 mlpf/pipeline.py --dataset cms --gpus 1 \
    --data-dir ./tensorflow_datasets --config parameters/pytorch/pyg-cms.yaml \
    --train --test --make-plots --num-epochs 10 --gpu-batch-multiplier 1 \
    --num-workers 4 --prefetch-factor 100 --checkpoint-freq 1 --ntrain 1000 --ntest 1000 --nvalid 1000
```

## Workflow

```mermaid
---
config:
  markdownAutoWrap: false
---
graph TD;
  subgraph genjob [genjob_pu55to75,genjob_nopu.sh]
    Samples(TTbar_14TeV_TuneCUETP8M1_cfi.py)-->|cmsDriver.py| gensim(standard GEN-SIM-RECO)
    gensim -->|PFAnalysisNtuplizer.cc| pfntuple(PFElements, CaloParticles, SimClusters: flat *.root)
  end
  subgraph dataprep [Dataset preprocessing]
    pfntuple-->|postprocessing2.py| postprocessing(MLPF inputs and targets: *.pkl.bz2);
    postprocessing -->|tfds build heptfds/cms_pf/ttbar.py| tfds(ML dataset splits 1-10: *.tfrecords)
  end
    pfntuple -->|mlpf/data/cms/plot_cms.py| dataset_plots(Dataset plots: *.pkl)
    postprocessing -->|mlpf/data/cms/plot_cms.py| dataset_plots
  subgraph ml [ML training & eval]
    tfds -->|mlpf/pipeline.py --train ...| checkpoints(checkpoint-epoch-loss.pth)
    checkpoints -->|mlpf/pipeline.py --load checkpoint.pth --test ... | predictions(Predictions: *.parquet)
    checkpoints -->|cms-validate-onnx.ipynb| onnx(ONNX model: *.onnx)
    predictions -->|mlpf/pipeline.py --load checkpoint.pth --make-plots | eval_plots(Validation plots: *.pdf)
  end
  subgraph inference
    onnx -->|cmsDriver ... -s RECO ... --procModifiers mlpf| mlpfnanoaod(BTV NANOAOD)
    mlpfnanoaod -->|cmssw-validation.ipynb| cmsswplots(CMSSW validation plots: *.pdf)
    mlpfnanoaod -->|cmssw-validation-data.ipynb| cmsswplots(CMSSW validation plots: *.pdf)
  end
```