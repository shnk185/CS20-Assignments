import tensorflow as tf
import numpy as np

a = tf.get_variable('a', shape=(3), dtype=tf.float32, initializer=tf.zeros_initializer())
b = tf.constant((float('inf'), float('inf'))
a[0] = tf.constant(1)
vals[0] = tf.constant(2)

with tf.Session() as sess:
    sess.run(tf.global_variables_initializer())
    print(sess.run(a))
    print(sess.run(b))
    print(sess.run(a[0]))
    print(sess.run(vals[0]))
