import tensorflow as tf
#import numpy
lesson = tf.constant([[15,35],[20,12],[16,31],[14,50]])

answer = tf.reduce_sum(lesson,axis=1).numpy()

print(answer)



