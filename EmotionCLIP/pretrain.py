import os
import torch
import numpy as np
from torch import nn
from sklearn.model_selection import train_test_split
from datasets import utils
from modules.ViViTEmotionNet import create_model
from utils.pretrainer import Pretrainer
import pprint
import argparse
import yaml

""" 与个体有关的实验 """
if __name__ == '__main__':
    datasets_type = "SEED"
    parser = argparse.ArgumentParser()
    if datasets_type == "SEED":
        parser.add_argument('--config', '-cfg', default='./configs/SEED_train.yaml')

    else:
        parser.add_argument('--config', '-cfg', default='./configs/SEED_IV_train.yaml')
    args = parser.parse_args()
    with open(args.config, 'r') as f:
        config = yaml.load(f, Loader=yaml.CLoader)
    pp = pprint.PrettyPrinter(indent=4)
    pp.pprint(config)

    utils.seed_torch(config['random_seed'])

    train_npy_path_list,  _ = utils.get_train_test_filets_path(config['data']['datasets_path'])

    train_path_list, test_path_list = train_test_split(train_npy_path_list, random_state=config['random_seed'], test_size=config['data']['test_size'])

    for idx in range(0, 1):
        print(f"feature = {config['network']['feature']}")

        model = create_model(config)
        print(model)  # 打印每一层的维度
        #summary(model, (4, 12, 64, 64))

        parameters = filter(lambda p: p.requires_grad, model.parameters())
        parameters = sum([np.prod(p.size()) for p in parameters]) / 1_000_000
        print('ViViTEmotionNet Trainable Parameters: %.3fM' % parameters)

        # 一机多卡设置 不占用 gpu0
        os.environ['CUDA_VISIBLE_DEVICES'] = config['gpu_device_id']  # 设置所有可以使用的显卡，共计四块
        device_ids = [i for i in range((len(config['gpu_device_id']) - 1) // 2 + 1)]  # 选中其中两块
        model = nn.DataParallel(model, device_ids=device_ids).cuda()  # 并行使用两块

        pretrainer = Pretrainer(config=config,
                          train_data_list=train_path_list,
                          val_data_list=test_path_list,
                          workers=config['data']['workers'],
                          model=model,
                          loss_function=torch.nn.CrossEntropyLoss(reduction="sum"),

                          save_result_path=f"./{datasets_type}_train_result/Temporal_{config['network']['temporal_type']}",
                          )
        pretrainer.training()
        print(f"feature = {config['network']['feature']} Pretraining end.")
