import pickle
with open('/home/garate/CHAR/data/train/0.pkl', 'rb') as f:
    data = pickle.load(f)

import numpy as np
hist = np.array(data['sdc_history_feature'])
print('sdc_history_feature shape:', hist.shape)
print('keys:', list(data.keys()))
