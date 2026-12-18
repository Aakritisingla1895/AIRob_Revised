import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from math import pi
import cv2

import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
from pathlib import Path
import argparse
parser=argparse.ArgumentParser()
parser.add_argument("--dataset", type=Path)
parser.add_argument("--checkpoint", type=Path)
parser.add_argument("--wheel", action="store_true")
args=parser.parse_args()

root = Path(__file__).resolve().parents[1]
base = args.dataset or root / "driving_dataset"
if not (base / "data.txt").is_file() and (base / "driving_dataset" / "data.txt").is_file():
    base = base / "driving_dataset"
if not (base / "data.txt").is_file():
    parser.error(f"data.txt not found under {base}")
DATA_FOLDER = str(base)
DATA_FILE = os.path.join(DATA_FOLDER, "data.txt")

x = []
y = []

train_batch_pointer = 0
test_batch_pointer = 0

with open(DATA_FILE) as f:
    for line in f:
        image_name, angle = line.split()
        
        image_path = os.path.join(DATA_FOLDER, image_name)
        x.append(image_path)
        
        angle_radians = float(angle) * (pi / 180)  #convert angle into radians
        y.append(angle_radians)
y = np.array(y)

split_ratio = int(len(x) * 0.8)

train_x = x[:split_ratio]
train_y = y[:split_ratio]

test_x = x[split_ratio:]
test_y = y[split_ratio:]

def weightVariable(shape):
    initial = tf.truncated_normal(shape = shape, stddev = 0.1)
    return tf.Variable(initial)

def bias_variable(shape):
    initial = tf.constant(0.1, shape=shape)
    return tf.Variable(initial)

def convolution(previous_input, filter_input, strides):
    return tf.nn.conv2d(previous_input, filter_input, strides = [1, strides, strides, 1], padding = "VALID")

x_input = tf.placeholder(tf.float32, shape = [None, 66, 200, 3], name = "Plc_1")
y_true = tf.placeholder(tf.float32, name = "Plc_2")

input_image = x_input


W_Conv1 = weightVariable([5,5,3,24])
B_Conv1 = bias_variable([24])
Conv1 = tf.nn.relu(convolution(input_image, W_Conv1, 2) + B_Conv1)

W_Conv2 = weightVariable([5,5,24,36])
B_Conv2 = bias_variable([36])
Conv2 = tf.nn.relu(convolution(Conv1, W_Conv2, 2) + B_Conv2)



W_Conv3 = weightVariable([5,5,36,48])
B_Conv3 = bias_variable([48])
Conv3 = tf.nn.relu(convolution(Conv2, W_Conv3, 2) + B_Conv3)



W_Conv4 = weightVariable([3,3,48,64])
B_Conv4 = bias_variable([64])
Conv4 = tf.nn.relu(convolution(Conv3, W_Conv4, 1) + B_Conv4)

W_Conv5 = weightVariable([3,3,64,64])
B_Conv5 = bias_variable([64])
Conv5 = tf.nn.relu(convolution(Conv4, W_Conv5, 1) + B_Conv5)

keep_prob = tf.placeholder(tf.float32)

W_FC1 = weightVariable([1152, 1164])
B_FC1 = bias_variable([1164])
FC1_Flatten = tf.reshape(Conv5, [-1, 1152]) 
Output_FC1 = tf.nn.relu(tf.matmul(FC1_Flatten, W_FC1) + B_FC1) 
Output_FC1_drop = tf.nn.dropout(Output_FC1, keep_prob)


W_FC2 = weightVariable([1164, 100])
B_FC2 = bias_variable([100])
Output_FC2 = tf.nn.relu(tf.matmul(Output_FC1_drop, W_FC2) + B_FC2) 
Output_FC2_drop = tf.nn.dropout(Output_FC2, keep_prob)

W_FC3 = weightVariable([100, 50])
B_FC3 = bias_variable([50])
Output_FC3 = tf.nn.relu(tf.matmul(Output_FC2_drop, W_FC3) + B_FC3) 
Output_FC3_drop = tf.nn.dropout(Output_FC3, keep_prob)


W_FC4 = weightVariable([50, 10])
B_FC4 = bias_variable([10])
Output_FC4 = tf.nn.relu(tf.matmul(Output_FC3_drop, W_FC4) + B_FC4) 
Output_FC4_drop = tf.nn.dropout(Output_FC4, keep_prob)


W_FC5 = weightVariable([10, 1])
B_FC5 = bias_variable([1])
y_predicted = tf.identity(tf.matmul(Output_FC4_drop, W_FC5) + B_FC5)

sess = tf.InteractiveSession()
saver = tf.train.Saver()
checkpoint = args.checkpoint or root / "Saver/model.ckpt"
if not Path(str(checkpoint) + ".index").is_file():
    parser.error(f"Missing checkpoint index: {checkpoint}.index")
saver.restore(sess, str(checkpoint))

img = cv2.imread(str(Path(__file__).with_name('steering_wheel_image.jpg')), 0)
rows, cols = img.shape

i = 0

while i < len(test_x) and cv2.waitKey(50) != ord("q"):
    full_image = cv2.imread(test_x[i])
    if full_image is None:
        print("Missing image:", test_x[i])
        i += 1
        continue
    cv2.imshow('Simulation environment frame Window', full_image)
    image = ((cv2.resize(full_image[-150:], (200, 66)) / 255.0).reshape((1, 66, 200, 3)))
    degrees = sess.run(y_predicted, feed_dict = {x_input: image, keep_prob: 1.0})[0][0] *180 / pi
    print("Predicted degrees: "+str(degrees))
    M = cv2.getRotationMatrix2D((cols/2,rows/2), -degrees, 1)
    dst = cv2.warpAffine(src = img, M = M, dsize = (cols, rows))
    if args.wheel:
        cv2.imshow("Steering Wheel", dst)
    i += 1

cv2.destroyAllWindows()