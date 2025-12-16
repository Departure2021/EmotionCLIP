import os
import random
import numpy as np
import torch

def get_train_test_filets_path(data_path: str, num_trial: int, test_sessionId=-1):
    """ 
    Using the dataset of 15 subjects in the test group+1 experimental group as the test set, 
    and the datasets of the other two experimental groups as the training set for model training
    """
    """ "../split_SEED_datasets" """

    train_npy_path_list = []
    test_npy_path_list = []
    for i in range(15):
        subject_path = os.path.join(data_path, f'subject_{i + 1}').replace('\\', '/')
        for j in range(3):
            session_path = os.path.join(subject_path, f'session_{j + 1}').replace('\\', '/')
            for trial in range(1, num_trial + 1):
                trial_path = os.path.join(session_path, f'trial_{trial}').replace('\\', '/')
                for _, __, files in os.walk(trial_path):
                    for file in files:
                        if os.path.splitext(file)[-1] == '.npy':
                            file_path = os.path.join(trial_path, file).replace('\\', '/')
                            if j == test_sessionId:
                                test_npy_path_list.append(file_path)
                            else:
                                train_npy_path_list.append(file_path)

    return train_npy_path_list, test_npy_path_list

# KFold
def get_subject_train_test_filets_path(data_path: str, num_trial: int, test_subjectId: int, test_sessionId=3):
    """ 
    Use the dataset of the subjectId+1 subject, test_dessionId+1 experimental group as the test set, 
    and the datasets of the other two experimental groups as the training set for model training
    """
    """ "../split_SEED_datasets" """

    assert test_subjectId <= 15 and test_subjectId >= 1, "test_subjectId must be between 1 and 15"
    assert test_sessionId <= 3 and test_sessionId >= 1, "test_sessionId must be between 1 and 3"

    train_npy_path_list = []
    session_path = os.path.join(data_path, f'subject_{test_subjectId}/session_{test_sessionId}').replace('\\', '/')

    for trial in range(1, num_trial + 1):
        trial_path = os.path.join(session_path, f'trial_{trial}').replace('\\', '/')
        for _, __, files in os.walk(trial_path):
            for file in files:
                if os.path.splitext(file)[-1] == '.npy':
                    file_path = os.path.join(trial_path, file).replace('\\', '/')
                    train_npy_path_list.append(file_path)

    return train_npy_path_list

# The first N trainings in each session, num_trial - N tests
def subject_dependent_files_path(data_path: str, num_train: int, num_trial: int, test_subjectId: int, test_sessionId=3):

    assert test_subjectId <= 15 and test_subjectId >= 1, "test_subjectId must be between 1 and 15"
    assert test_sessionId <= 3 and test_sessionId >= 1, "test_sessionId must be between 1 and 3"

    train_path_list, test_path_list = [], []
    session_path = os.path.join(data_path, f'subject_{test_subjectId}/session_{test_sessionId}').replace('\\', '/')
    for trial in range(1, num_train + 1):
        trial_path = os.path.join(session_path, f'trial_{trial}').replace('\\', '/')
        for _, __, files in os.walk(trial_path):
            for file in files:
                if os.path.splitext(file)[-1] == '.npy':
                    file_path = os.path.join(trial_path, file).replace('\\', '/')
                    train_path_list.append(file_path)

    for trial in range(num_train + 1, num_trial + 1):
        trial_path = os.path.join(session_path, f'trial_{trial}').replace('\\', '/')
        for _, __, files in os.walk(trial_path):
            for file in files:
                if os.path.splitext(file)[-1] == '.npy':
                    file_path = os.path.join(trial_path, file).replace('\\', '/')
                    test_path_list.append(file_path)
    return train_path_list, test_path_list


# getSub
def get_subject_train_filets_path(data_path: str, subjectId: int):
    """ 
    Use the dataset of the subjectId+1 subject, test_dessionId+1 experimental group as the test set, 
    and the datasets of the other two experimental groups as the training set for model training
    """
    """ "../split_SEED_datasets" """

    assert subjectId <= 15 and subjectId >= 1, "subjectId must be between 1 and 15"

    train_npy_path_list = []
    for sessionId in range(1, 4):
        session_path = os.path.join(data_path, f'subject_{subjectId}/session_{sessionId}').replace('\\', '/')
        for _, __, files in os.walk(session_path):
            for file in files:
                if os.path.splitext(file)[-1] == '.npy':
                    file_path = os.path.join(session_path, file).replace('\\', '/')
                    train_npy_path_list.append(file_path)

    return train_npy_path_list

# Cross-Subject
def get_cross_subject_train_test_filets_path(data_path: str, num_trial: int, test_subjectId=1, sessionId=-1):
    """ 
    Use the dataset of the experiment with the test_SsubjectId user session Id as the test set
    In addition, the experimental dataset of 14 users' session IDs will be used as the training set for model training
    """
    """ "../split_SEED_datasets" """
    assert sessionId <= 3 and sessionId >= 1, "test_experimentID must be between 1 and 3"
    assert test_subjectId <= 15 and test_subjectId >= 1, "test_subjectId must be between 1 and 15"

    train_npy_path_list = []
    test_npy_path_list = []
    for i in range(15):
        session_path = os.path.join(data_path, f'subject_{i + 1}/session_{sessionId}').replace('\\', '/')

        for trial in range(1, num_trial + 1):
            trial_path = os.path.join(session_path, f'trial_{trial}').replace('\\', '/')
            for _, __, files in os.walk(trial_path):
                for file in files:
                    if os.path.splitext(file)[-1] == '.npy':
                        file_path = os.path.join(trial_path, file).replace('\\', '/')
                        if (i + 1) == test_subjectId:
                            test_npy_path_list.append(file_path)
                        else:
                            train_npy_path_list.append(file_path)

    return train_npy_path_list, test_npy_path_list

# Cross-Subject: Subject Independent Training for SEED-IV Dataset
def get_cross_subject_all_session_filets_path(data_path: str, num_trial: int, test_subjectId=1):
    """
    Use the dataset from the experiment of user test_SsubjectId as the test set
    In addition, the experimental dataset of 14 users' session IDs will be used as the training set for model training
    """
    """ : "../split_SEED_datasets" """
    assert test_subjectId <= 15 and test_subjectId >= 1, "test_subjectId must be between 1 and 15"

    train_npy_path_list = []
    test_npy_path_list = []
    for i in range(15):
        for sessionId in range(1, 4):
            session_path = os.path.join(data_path, f'subject_{i + 1}/session_{sessionId}').replace('\\', '/')

            for trial in range(1, num_trial + 1):
                trial_path = os.path.join(session_path, f'trial_{trial}').replace('\\', '/')
                for _, __, files in os.walk(trial_path):
                    for file in files:
                        if os.path.splitext(file)[-1] == '.npy':
                            file_path = os.path.join(trial_path, file).replace('\\', '/')
                            if (i + 1) == test_subjectId:
                                test_npy_path_list.append(file_path)
                            else:
                                train_npy_path_list.append(file_path)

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
            for _, __, files in os.walk(session_path):
                for file in files:
                    if os.path.splitext(file)[-1] == '.npy':
                        file_path = os.path.join(session_path, file).replace('\\', '/')
                        if (j + 1) == train_session:
                            train_npy_path_list.append(file_path)
                        elif (j + 1) == test_session:
                            test_npy_path_list.append(file_path)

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
            for _, __, files in os.walk(trial_path):
                for file in files:
                    if os.path.splitext(file)[-1] == '.npy':
                        file_path = os.path.join(trial_path, file).replace('\\', '/')
                        if (j) == train_session:
                            train_npy_path_list.append(file_path)
                        elif (j) == test_session:
                            test_npy_path_list.append(file_path)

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

        support_set += support_samples
        query_set += query_samples

    train_dataset += support_set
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