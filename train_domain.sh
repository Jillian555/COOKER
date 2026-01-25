method=ours
datasets=('GitHub' 'LastFMAsia' 'DeezerEurope')
#datasets=('WikiCS' 'Facebook' 'Chameleon' 'Squirrel')
#datasets=('Citeseer' 'Pubmed' 'CoauthorCS' 'DBLP')
#datasets=('Pubmed' 'Photo' 'WikiCS' 'Airport')
#datasets=('CoauthorCS' 'Computer' 'Chameleon' 'DeezerEurope')
#datasets=('Cora' 'Facebook' 'LastFMAsia' 'Squirrel')
echo "${datasets[@]}"
n=${#datasets[@]} 
for i in $(seq 1 $n); do
  python train.py --backbone GCN \
       --gpu 0 \
       --ILmode domainIL \
       --inter-task-edges False \
       --minibatch False \
       --method $method \
       --ours_args "'latdim': 512; 'rank': 128; 'caa_coef': 0.01; 'taa_coef': 0.001; 'comp_coef': 0.001; 'n': 20;
       'edge_ratio':0.9; 'w_ratio1':0.1; 'w_ratio2':0.1" \
       --repeats 5 \
       --multi-datasets "${datasets[@]}"
  datasets=(${datasets[-1]} ${datasets[@]:0:${#datasets[@]}-1})
done



