# Collaborative Knowledge Extraction and Integration for Graph Domain Incremental Learning (COOKER)
This is the official repository for the paper [Collaborative Knowledge Extraction and Integration for Graph Domain Incremental Learning] (KDD 2026).
![Framework](framework.png)


### Environment

```
python==3.8.0
cuda==11.7
torch==1.7.1
DGL==0.6.1
```


### Quick Start

Unzip datas in the ROOT directory :
```
unzip datas.zip
```

To train and evaluate our method, run the following command in the ROOT directory :
```
bash train_GDIL.sh
```

# Cite
If you find this repository helpful, please click the ⭐Star and cite our paper:
```
@inproceedings{COOKER,
  author    = {Jialu Li and Yu Wang and Wanyu Lin and Pengfei Zhu},
  title     = {Collaborative Knowledge Extraction and Integration for Graph Domain Incremental Learning},
  booktitle = {ACM SIGKDD Conference on Knowledge Discovery and Data Mining},
  year      = {2026}
  pages     = {1-12},
}
```
