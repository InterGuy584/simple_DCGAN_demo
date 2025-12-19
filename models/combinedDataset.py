from torch.utils.data import Dataset

class CombinedDataset(Dataset):
    def __init__(self, dataset1, dataset2):
        self.dataset1 = dataset1
        self.dataset2 = dataset2
        self.len1 = len(dataset1)
        self.len2 = len(dataset2)
        self.total_len = self.len1 + self.len2

    def __len__(self):
        return self.total_len

    def __getitem__(self, idx):
        if idx < self.len1:
            x, _ = self.dataset1[idx]   # ignore original label
            y = 0                       # label = 0 → dataset 1
        else:
            x, _ = self.dataset2[idx - self.len1]
            y = 1                       # label = 1 → dataset 2
        return x, y