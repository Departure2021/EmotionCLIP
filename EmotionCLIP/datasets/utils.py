import os
import random
import numpy as np
import torch

# 8 2分
def get_train_test_filets_path(data_path: str, num_trial: int, test_sessionId=-1):
    """ 采用 15 个受试者第 test_sessionId + 1 组实验的数据集做测试集, 另外两组实验的数据集做训练集，进行模型训练 """
    """ 数据集路径: "../split_SEED_datasets" """

    train_npy_path_list = []  # 训练集文件路径
    test_npy_path_list = [] # 测试集文件路径
    for i in range(15):
        subject_path = os.path.join(data_path, f'subject_{i + 1}').replace('\\', '/')
        for j in range(3):
            session_path = os.path.join(subject_path, f'session_{j + 1}').replace('\\', '/')
            for trial in range(1, num_trial + 1):
                trial_path = os.path.join(session_path, f'trial_{trial}').replace('\\', '/')
                for _, __, files in os.walk(trial_path):  # os.walk会便利该目录下的所有文件
                    for file in files:
                        if os.path.splitext(file)[-1] == '.npy':  # 判断文件格式是否符合npy格式
                            file_path = os.path.join(trial_path, file).replace('\\', '/')
                            if j == test_sessionId:
                                test_npy_path_list.append(file_path)  # 存储文件的相对路径
                            else:
                                train_npy_path_list.append(file_path)  # 存储文件的相对路径

    return train_npy_path_list, test_npy_path_list

# KFold
def get_subject_train_test_filets_path(data_path: str, num_trial: int, test_subjectId: int, test_sessionId=3):
    """ 采用第 subjectId + 1 个受试者第 test_sessionId + 1 组实验的数据集做测试集， 另外两组实验的数据集做训练集，进行模型训练 """
    """ 数据集路径: "../split_SEED_datasets" """

    assert test_subjectId <= 15 and test_subjectId >= 1, "test_subjectId must be between 1 and 15"
    assert test_sessionId <= 3 and test_sessionId >= 1, "test_sessionId must be between 1 and 3"

    train_npy_path_list = []  # 训练集文件路径
    session_path = os.path.join(data_path, f'subject_{test_subjectId}/session_{test_sessionId}').replace('\\', '/')

    for trial in range(1, num_trial + 1):
        trial_path = os.path.join(session_path, f'trial_{trial}').replace('\\', '/')
        for _, __, files in os.walk(trial_path):  # os.walk会便利该目录下的所有文件
            for file in files:
                if os.path.splitext(file)[-1] == '.npy':  # 判断文件格式是否符合npy格式
                    file_path = os.path.join(trial_path, file).replace('\\', '/')
                    train_npy_path_list.append(file_path)  # 存储文件的相对路径

    return train_npy_path_list

# 每个 session 中前 N 个训练，num_trial - N 个测试
def subject_dependent_files_path(data_path: str, num_train: int, num_trial: int, test_subjectId: int, test_sessionId=3):

    assert test_subjectId <= 15 and test_subjectId >= 1, "test_subjectId must be between 1 and 15"
    assert test_sessionId <= 3 and test_sessionId >= 1, "test_sessionId must be between 1 and 3"

    train_path_list, test_path_list = [], []  # 训练集文件路径
    session_path = os.path.join(data_path, f'subject_{test_subjectId}/session_{test_sessionId}').replace('\\', '/')
    for trial in range(1, num_train + 1):
        trial_path = os.path.join(session_path, f'trial_{trial}').replace('\\', '/')
        for _, __, files in os.walk(trial_path):  # os.walk会便利该目录下的所有文件
            for file in files:
                if os.path.splitext(file)[-1] == '.npy':  # 判断文件格式是否符合npy格式
                    file_path = os.path.join(trial_path, file).replace('\\', '/')
                    train_path_list.append(file_path)  # 存储文件的相对路径

    for trial in range(num_train + 1, num_trial + 1):
        trial_path = os.path.join(session_path, f'trial_{trial}').replace('\\', '/')
        for _, __, files in os.walk(trial_path):  # os.walk会便利该目录下的所有文件
            for file in files:
                if os.path.splitext(file)[-1] == '.npy':  # 判断文件格式是否符合npy格式
                    file_path = os.path.join(trial_path, file).replace('\\', '/')
                    test_path_list.append(file_path)  # 存储文件的相对路径
    return train_path_list, test_path_list


# getSub
def get_subject_train_filets_path(data_path: str, subjectId: int):
    """ 采用第 subjectId + 1 个受试者第 test_sessionId + 1 组实验的数据集做测试集， 另外两组实验的数据集做训练集，进行模型训练 """
    """ 数据集路径: "../split_SEED_datasets" """

    assert subjectId <= 15 and subjectId >= 1, "subjectId must be between 1 and 15"

    train_npy_path_list = []  # 训练集文件路径
    for sessionId in range(1, 4):
        session_path = os.path.join(data_path, f'subject_{subjectId}/session_{sessionId}').replace('\\', '/')
        for _, __, files in os.walk(session_path):  # os.walk会便利该目录下的所有文件
            for file in files:
                if os.path.splitext(file)[-1] == '.npy':  # 判断文件格式是否符合npy格式
                    file_path = os.path.join(session_path, file).replace('\\', '/')
                    train_npy_path_list.append(file_path)  # 存储文件的相对路径

    return train_npy_path_list

# Cross-Subject
def get_cross_subject_train_test_filets_path(data_path: str, num_trial: int, test_subjectId=1, sessionId=-1):
    """ 采用第 test_subjectId 个用户 sessionId 的实验的数据集做测试集
    另外14个用户的 sessionId 实验数据集做训练集，进行模型训练
    """
    """ 数据集路径: "../split_SEED_datasets" """
    assert sessionId <= 3 and sessionId >= 1, "test_experimentID must be between 1 and 3"
    assert test_subjectId <= 15 and test_subjectId >= 1, "test_subjectId must be between 1 and 15"

    train_npy_path_list = []  # 训练集文件路径
    test_npy_path_list = [] # 测试集文件路径
    for i in range(15):
        session_path = os.path.join(data_path, f'subject_{i + 1}/session_{sessionId}').replace('\\', '/')

        for trial in range(1, num_trial + 1):
            trial_path = os.path.join(session_path, f'trial_{trial}').replace('\\', '/')
            for _, __, files in os.walk(trial_path):  # os.walk会便利该目录下的所有文件
                for file in files:
                    if os.path.splitext(file)[-1] == '.npy':  # 判断文件格式是否符合npy格式
                        file_path = os.path.join(trial_path, file).replace('\\', '/')
                        if (i + 1) == test_subjectId:
                            test_npy_path_list.append(file_path)  # 存储文件的相对路径
                        else:
                            train_npy_path_list.append(file_path)  # 存储文件的相对路径

    return train_npy_path_list, test_npy_path_list

# Cross-Subject: 用于 SEED-IV 数据集的 Subject-Independent 训练
def get_cross_subject_all_session_filets_path(data_path: str, num_trial: int, test_subjectId=1):
    """
    采用第 test_subjectId 个用户的实验的数据集做测试集
    另外14个用户的 sessionId 实验数据集做训练集，进行模型训练
    """
    """ 数据集路径: "../split_SEED_datasets" """
    assert test_subjectId <= 15 and test_subjectId >= 1, "test_subjectId must be between 1 and 15"

    train_npy_path_list = []  # 训练集文件路径
    test_npy_path_list = [] # 测试集文件路径
    for i in range(15):
        for sessionId in range(1, 4):
            session_path = os.path.join(data_path, f'subject_{i + 1}/session_{sessionId}').replace('\\', '/')

            for trial in range(1, num_trial + 1):
                trial_path = os.path.join(session_path, f'trial_{trial}').replace('\\', '/')
                for _, __, files in os.walk(trial_path):  # os.walk会便利该目录下的所有文件
                    for file in files:
                        if os.path.splitext(file)[-1] == '.npy':  # 判断文件格式是否符合npy格式
                            file_path = os.path.join(trial_path, file).replace('\\', '/')
                            if (i + 1) == test_subjectId:
                                test_npy_path_list.append(file_path)  # 存储文件的相对路径
                            else:
                                train_npy_path_list.append(file_path)  # 存储文件的相对路径

    return train_npy_path_list, test_npy_path_list

# Cross-Session
def get_cross_session_train_test_filets_path(data_path: str, train_session=-11, test_session=-1):
    assert train_session <= 3 and train_session >= 1, "train_session must be between 1 and 3"
    assert test_session <= 3 and test_session >= 1, "test_session must be between 1 and 3"

    train_npy_path_list = []
    test_npy_path_list = []

    for i in range(15):
        subject_path = os.path.join(data_path, f'subject_{i + 1}').replace('\\', '/')
        for j in range(3):
            session_path = os.path.join(subject_path, f'session_{j + 1}').replace('\\', '/')
            for _, __, files in os.walk(session_path):  # os.walk会便利该目录下的所有文件
                for file in files:
                    if os.path.splitext(file)[-1] == '.npy':  # 判断文件格式是否符合npy格式
                        file_path = os.path.join(session_path, file).replace('\\', '/')
                        if (j + 1) == train_session:
                            train_npy_path_list.append(file_path)  # 存储文件的相对路径
                        elif (j + 1) == test_session:
                            test_npy_path_list.append(file_path)  # 存储文件的相对路径

    return train_npy_path_list, test_npy_path_list

# Cross-Session one session
def get_subject_cross_session_train_test_filets_path(data_path: str, subjectID: int, num_trial: int, train_session=-11, test_session=-1):
    assert train_session <= 3 and train_session >= 1, "train_session must be between 1 and 3"
    assert test_session <= 3 and test_session >= 1, "test_session must be between 1 and 3"

    train_npy_path_list = []
    test_npy_path_list = []

    subject_path = os.path.join(data_path, f'subject_{subjectID}').replace('\\', '/')
    for j in range(1, 4):
        session_path = os.path.join(subject_path, f'session_{j}').replace('\\', '/')

        for trial in range(1, num_trial + 1):
            trial_path = os.path.join(session_path, f'trial_{trial}').replace('\\', '/')
            for _, __, files in os.walk(trial_path):  # os.walk会便利该目录下的所有文件
                for file in files:
                    if os.path.splitext(file)[-1] == '.npy':  # 判断文件格式是否符合npy格式
                        file_path = os.path.join(trial_path, file).replace('\\', '/')
                        if (j) == train_session:
                            train_npy_path_list.append(file_path)  # 存储文件的相对路径
                        elif (j) == test_session:
                            test_npy_path_list.append(file_path)  # 存储文件的相对路径

    return train_npy_path_list, test_npy_path_list

# Cross Subject N-Shot
def cross_subject_n_shot(test_path_list, num_shot, num_classes):

    class_label_list = [[] for _ in range(num_classes)]
    support_set, query_set, train_dataset = [], [], []
    for path_name in test_path_list:
        label = os.path.splitext(path_name)[0].split('_')[-1]
        class_label_list[int(label)].append(path_name)

    for class_label in range(len(class_label_list)):
        support_samples = random.sample(class_label_list[class_label], num_shot)

        query_samples = [sample for sample in class_label_list[class_label] if sample not in support_samples]

        # 将支持集和查询集存储到对应的字典中
        support_set += support_samples
        query_set += query_samples

        # 加载支持集和查询集数据，进行模型训练和测试
    train_dataset += support_set
    # 返回结果
    return train_dataset, query_set

def seed_torch(seed=42):
    seed = int(seed)
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.enabled = True