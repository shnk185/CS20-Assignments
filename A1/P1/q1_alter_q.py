import os
os.environ['TF_CPP_MIN_LOG_LEVEL']='2'

import tensorflow as tf

sess = tf.InteractiveSession()

# alternate 1-d if x was a row matrix
x = tf.constant([[29.05088806, 27.61298943, 31.19073486, 29.35532951, 30.97266006,
 26.67541885, 38.08450317, 20.74983215, 34.94445419, 34.45999146, 29.06485367,
 36.01657104, 27.88236427, 20.56035233, 30.20379066, 29.51215172, 33.71149445,
 28.59134293, 36.05556488, 28.66994858]])
p = tf.constant(30., shape=x.shape)
print(p.eval())
x_ind = tf.where(tf.greater(x,p), name='greater_indices')
print(sess.run(x_ind))
x_gr = tf.gather_nd(x, indices=x_ind, name='greater_elements')
print(sess.run(x_gr))
