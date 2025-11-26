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
from utils.trainer_entropy import Trainer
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

	for train_session in range(1, 3):
		for test_session in range(train_session + 1, 4):
			for subjectId in range(1, 16):
				print(f"Train_session = {train_session}, Test_session = {test_session}, SubjectId = {subjectId}")


				train_path_list, test_list = utils.get_subject_cross_session_train_test_filets_path(
                    config['data']['datasets_path'],
                    subjectID=subjectId,
                    num_trial=config['data']['num_trial'],
                    train_session=train_session,
                    test_session=test_session
                )

				train_path_list_1, test_path_list = utils.cross_subject_n_shot(test_list, num_shot=config['data']['num_shot'], num_classes=config['data']['num_classes'])
				train_path_list += train_path_list_1

				#os.environ['CUDA_VISIBLE_DEVICES'] = config['gpu_device_id']
				#device_ids = [i for i in range((len(config['gpu_device_id']) - 1) // 2 + 1)]
				device_ids = [int(id) for id in config['gpu_device_id'].split(",")]
				device = "cuda" if torch.cuda.is_available() else "cpu"
				model_clip, preprocess = clip.load("./clip_weights/ViT-B-16.pt", device=device)

				model_image = create_model(config)
				model_image = ImageCLIP(model_image)
				model_text = TextCLIP(model_clip)

				model_image = nn.DataParallel(model_image, device_ids=device_ids).cuda()
				model_text = nn.DataParallel(model_text, device_ids=device_ids).cuda()

				start_epoch = config['solver']['start_epoch']

				if config['isPretrain']:
					if os.path.isfile(config['pretrain']):
						print(("=> loading checkpoint '{}'".format(config['pretrain'])))
						checkpoint = torch.load(config['pretrain'])
						model_image.load_state_dict(checkpoint['model_state_dict'], strict=False)
						del checkpoint
					else:
						print(("=> no checkpoint found at '{}'".format(config.pretrain)))
				elif config['isResume']:
					if os.path.isfile(config['resume']):
						print(("=> loading checkpoint '{}'".format(config['resume'])))
						checkpoint = torch.load(config['resume'])
						model_image.load_state_dict(checkpoint['ViViTEmotion_state_dict'])
						start_epoch = checkpoint['epoch'] + 1
						print(("=> loaded checkpoint (epoch {})".format(start_epoch)))
						del checkpoint
					else:
						print(("=> no checkpoint found at '{}'".format(config.pretrain)))

				#print(model_text.state_dict())

				parameters_image = filter(lambda p: p.requires_grad, model_image.parameters())
				parameters_image = sum([np.prod(p.size()) for p in parameters_image]) / 1_000_000
				print('model_image Trainable Parameters: %.3fM' % parameters_image)

				parameters_text = filter(lambda p: p.requires_grad, model_text.parameters())
				parameters_text = sum([np.prod(p.size()) for p in parameters_text]) / 1_000_000
				print('parameters_text Trainable Parameters: %.3fM' % parameters_text)
				print('Total Trainable Parameters: %.3fM' % (parameters_image + parameters_text))

				#convert_models_to_fp32(model_text)
				#convert_models_to_fp32(model_image)

				trainer = Trainer(config=config,
								  train_data_list=train_path_list,
								  val_data_list=test_path_list,
								  workers=config['data']['workers'],
								  model_text=model_text,
								  model_image=model_image,
								  start_epoch=start_epoch,
								  save_result_path=f"./{datasets_type}_train_result/Cross_Session/train_session{train_session}_test_session{test_session}_subject_{subjectId}",
								  )
				maxAcc = trainer.training()
				del model_image
				del model_clip
				print(f"Train_session_{train_session}Test_session{test_session} SubjectId = {subjectId} Cross-Session accuracys: {maxAcc}")


if __name__ == '__main__':
	main()
