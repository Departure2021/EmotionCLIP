# Code for "ActionCLIP: ActionCLIP: A New Paradigm for Action Recognition"
# arXiv:
# Mengmeng Wang, Jiazheng Xing, Yong Liu


from tqdm import tqdm
import argparse
import shutil
from pathlib import Path
import yaml


from utils.KLLoss import KLLoss

import os
import torch
import numpy as np
from torch import nn
import clip
from sklearn.model_selection import train_test_split
from datasets import utils
from modules.ViViTEmotionNet import create_model
from utils.trainer import Trainer
from utils.tools import *
import pprint

class TextCLIP(nn.Module):
	def __init__(self, model):
		super(TextCLIP, self).__init__()
		self.model = model

	def forward(self, text):
		return self.model.encode_text(text)


class ImageCLIP(nn.Module):
	def __init__(self, model):
		super(ImageCLIP, self).__init__()
		self.model = model

	def forward(self, image):
		return self.model.encode_image(image)

def main():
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

	for test_subjectId in range(1, 16):
		for sessionId in range(1, 2):
			print(f"Test_Subject = {test_subjectId} session = {sessionId}")
			# train_npy_path_list = utils.get_subject_train_filets_path(config['data']['datasets_path'], subjectId=subjectId)
			# train_path_list, test_path_list = train_test_split(train_npy_path_list, random_state=config['random_seed'], test_size=config['data']['test_size'])

			train_path_list, test_path_list = utils.get_cross_subject_train_test_filets_path(
				config['data']['datasets_path'], test_subjectId=test_subjectId, sessionId=sessionId)

			# few_shot = test_path_list[0:9]
			# train_path_list = train_path_list.append(few_shot)
			# test_path_list = test_path_list[9:]
			# train_path_list, test_path_list = utils.get_cross_subject_all_session_filets_path(config['data']['datasets_path'],test_subjectId=test_subjectId)

			device = "cuda" if torch.cuda.is_available() else "cpu"
			model_clip, preprocess = clip.load("./clip_weights/ViT-B-16.pt", device=device)

			model_image = create_model(config)
			model_image = ImageCLIP(model_image)
			model_text = TextCLIP(model_clip)

			os.environ['CUDA_VISIBLE_DEVICES'] = config['gpu_device_id']
			device_ids = [int(id) for id in config['gpu_device_id'].split(",")]

			model_image = nn.DataParallel(model_image, device_ids=device_ids).cuda()
			model_text = nn.DataParallel(model_text, device_ids=device_ids).cuda()

			if config['pretrain']:
				if os.path.isfile(config['pretrain']):
					print(("=> loading checkpoint '{}'".format(config['pretrain'])))
					checkpoint = torch.load(config['pretrain'])
					model_image.load_state_dict(checkpoint['model_state_dict'], strict=False)
					del checkpoint
				else:
					print(("=> no checkpoint found at '{}'".format(config.pretrain)))

			parameters_image = filter(lambda p: p.requires_grad, model_image.parameters())
			parameters_image = sum([np.prod(p.size()) for p in parameters_image]) / 1_000_000
			print('model_image Trainable Parameters: %.3fM' % parameters_image)

			parameters_text = filter(lambda p: p.requires_grad, model_text.parameters())
			parameters_text = sum([np.prod(p.size()) for p in parameters_text]) / 1_000_000
			print('parameters_text Trainable Parameters: %.3fM' % parameters_text)
			print('Total Trainable Parameters: %.3fM' % (parameters_image + parameters_text))

			convert_models_to_fp32(model_text)
			convert_models_to_fp32(model_image)

			trainer = Trainer(config=config,
							  train_data_list=train_path_list,
							  val_data_list=test_path_list,
							  workers=config['data']['workers'],
							  model_clip=model_clip,
							  model_image=model_image,

							  save_result_path=f"./{datasets_type}_train_result/Cross_subject/test_subjectId_{test_subjectId}/session_{sessionId}",
							  )
			maxAcc = trainer.training()
			del model_image
			del model_clip
			print(f"Test_Subject = {test_subjectId} session = {sessionId} maxACC = {maxAcc}")


if __name__ == '__main__':
	main()
