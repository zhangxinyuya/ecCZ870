# ecCZ870 & ecFB

[![DOI](https://img.shields.io/badge/DOI-10.1021%2Facssynbio.6c00531-blue)](https://doi.org/10.1021/acssynbio.6c00531)

This repository contains the code for the paper:

> **Enzyme-Constrained Model ecCZ870 and ecFB Workflow Empower Rational Metabolic Engineering of *Corynebacterium glutamicum***
> Xinyu Zhang, Mengjiao Mi, Zhilin Ouyang, Ying Lin, Suiping Zheng\*
> *ACS Synthetic Biology* (2026). https://doi.org/10.1021/acssynbio.6c00531

<img width="2699" height="1054" alt="TOC" src="https://github.com/user-attachments/assets/ba5c89b5-215c-46ba-b870-0902b544cf79" />


## Contents

- **ecCZ870**: an enzyme-constrained genome-scale metabolic model of *Corynebacterium glutamicum*, built with the ECMpy 2.0 workflow.
- **ecFB**: a workflow for finding metabolic engineering targets with ecCZ870. It includes an adapted iBridge component.

## Installation

Clone the repository:

```bash
git clone https://github.com/zhangxinyuya/ecCZ870.git
cd ecCZ870
```

Install the required packages:

```bash
python -m pip install -r requirements.txt
```

## Usage

Open the Jupyter notebooks from the project root directory and run the cells in order. Update the input and output paths as needed, and keep the repository directory structure unchanged.

## Citation

If you use ecCZ870 or ecFB in your work, please cite our paper:

> Zhang, X., Mi, M., Ouyang, Z., Lin, Y., Zheng, S., 2026. Enzyme-Constrained Model ecCZ870 and ecFB Workflow Empower Rational Metabolic Engineering of *Corynebacterium glutamicum*. *ACS Synthetic Biology*. https://doi.org/10.1021/acssynbio.6c00531

```bibtex
@article{zhang2026eccz870,
  title   = {Enzyme-Constrained Model ecCZ870 and ecFB Workflow Empower Rational Metabolic Engineering of Corynebacterium glutamicum},
  author  = {Zhang, Xinyu and Mi, Mengjiao and Ouyang, Zhilin and Lin, Ying and Zheng, Suiping},
  journal = {ACS Synthetic Biology},
  year    = {2026},
  doi     = {10.1021/acssynbio.6c00531}
}
```

Please also cite the methods these workflows are based on:

- **ecCZ870 construction (ECMpy 2.0):**
  Mao, Z., Niu, J., Zhao, J., Huang, Y., Wu, K., Yun, L., Guan, J., Yuan, Q., Liao, X., Wang, Z., Ma, H., 2024. ECMpy 2.0: A Python package for automated construction and analysis of enzyme-constrained models. *Synthetic and Systems Biotechnology* 9, 494–502. https://doi.org/10.1016/j.synbio.2024.04.005

- **ecFB (iBridge):**
  Kim, W.J., Lee, Y., Kim, H.U., Ryu, J.Y., Yang, J.E., Lee, S.Y., 2023. Genome-wide identification of overexpression and downregulation gene targets based on the sum of covariances of the outgoing reaction fluxes. *Cell Systems* 14, 990–1001.e5. https://doi.org/10.1016/j.cels.2023.10.005

## Acknowledgements

### ECMpy 2.0
The enzyme-constrained model construction workflow is based on ECMpy 2.0, developed by Professor Zhitao Mao and Professor Hongwu Ma's research group ([original repository](https://github.com/tibbdc/ECMpy)). We thank them for developing and sharing this workflow.

### iBridge Algorithm
The iBridge component of the ecFB workflow is based on the iBridge algorithm, developed by Professor Sang Yup Lee's research group ([original repository](https://github.com/kaistsystemsbiology/MEResource)). We are grateful to Professor Lee and his group for sharing the algorithm and for allowing us to adapt their code for this project.
