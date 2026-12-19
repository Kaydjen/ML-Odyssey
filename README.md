# Machine Learning Odyssey

<details>
<summary><strong>K-Means.ipynb</strong></summary>

[Open K-Means.ipynb](K-Means.ipynb)

```python
import numpy as np
import matplotlib.pyplot as plt

X = np.array([
    [1, 1],
    [1, 1.1],
    [1, 2],
    [2, 1],
    [2, 2],
    [8, 8],
    [8, 9],
    [9, 8],
    [9, 9]
])

K = 2
centroids = [X[0], X[5]]

plt.style.use("dark_background") # yeeeee, i finally found a dark background!!
```

```python
def show_graph(points_colors=None, centroids_colors=None):

    plt.figure()
    
    if points_colors is None:
        points_colors = ["green" for x in X]
    if centroids_colors is None:
        centroids_colors = ["red" for c in range(0, K)]
    
    plt.scatter(
        [pair[0] for pair in X], 
        [pair[1] for pair in X], 
        c=points_colors,
        s=2, 
    )

    plt.scatter(
        [point[0] for point in centroids],
        [point[1] for point in centroids],
        s=100,
        c=centroids_colors,
        linewidths=1,
        marker="x",    
    )

    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.title("K-Means")

    plt.show() # i know, i know - i dont really need this... but just let it be
```

```python
show_graph()
```

![K-Means plot 1](assets/K-Means/plot_01.png)

```python
def calculate_distance(point, centroid):
    x_distance = point[0] - centroid[0]
    y_distance = point[1] - centroid[1]

    return (x_distance**2 + y_distance**2)**0.5
```

```python
def assignment():
    nearest_index = []
    
    for point in X:
        nearest_centroid = 0
        min_distance = calculate_distance(point, centroids[0])
    
        for i in range(1, K):
            distance = calculate_distance(point, centroids[i])
    
            if distance < min_distance:
                min_distance = distance
                nearest_centroid = i
    
        nearest_index.append(nearest_centroid)

    colormap = plt.colormaps["rainbow"].resampled(K) # that's better than an if-else statement
    points_colors = [colormap(i) for i in nearest_index]
    centroids_colors = [colormap(i) for i in range(0, K)];

    
    print(nearest_index)
    show_graph(points_colors=points_colors, centroids_colors=centroids_colors)
    return nearest_index
```

```python
def update(nearest_index):
    new_centroids = []

    for i in range(K):
        cluster_points = []

        for j in range(len(X)):
            if nearest_index[j] == i:
                cluster_points.append(X[j])

        x_sum = 0
        y_sum = 0

        for point in cluster_points:
            x_sum += point[0]
            y_sum += point[1]

        new_x = x_sum / len(cluster_points)
        new_y = y_sum / len(cluster_points)

        new_centroids.append([new_x, new_y])

    return new_centroids
```

```python
max_iterations=100

for iteration in range(max_iterations):
    nearest_index = assignment()

    new_centroids = update(nearest_index)

    if np.allclose(centroids, new_centroids):
        centroids = new_centroids
        break

    centroids = new_centroids
```

```text
[0, 0, 0, 0, 0, 1, 1, 1, 1]
```

![K-Means plot 2](assets/K-Means/plot_02.png)

```text
[0, 0, 0, 0, 0, 1, 1, 1, 1]
```

![K-Means plot 3](assets/K-Means/plot_03.png)

</details>

<details>
<summary><strong>K-Means_large.ipynb</strong></summary>

[Open K-Means_large.ipynb](K-Means_large.ipynb)

```python
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)

group_centers = np.array([
    [-14, -12],
    [-14,  12],
    [  0,   0],
    [ 14, -12],
    [ 14,  12]
])

clusters = [
    rng.normal(loc=center, scale=4.5, size=(100, 2))
    for center in group_centers
]

X = np.vstack(clusters)

K = 5
centroids = X[[329, 424, 397, 342, 388]].copy()

plt.style.use("dark_background") # yeeeee, i finally found a dark background!!
```

```python
def show_graph(points_colors=None, centroids_colors=None):

    plt.figure()
    
    if points_colors is None:
        points_colors = ["green" for x in X]
    if centroids_colors is None:
        centroids_colors = ["red" for c in range(0, K)]
    
    plt.scatter(
        [pair[0] for pair in X], 
        [pair[1] for pair in X], 
        c=points_colors,
        s=2, 
    )

    plt.scatter(
        [point[0] for point in centroids],
        [point[1] for point in centroids],
        s=100,
        c=centroids_colors,
        linewidths=1,
        marker="x",    
    )

    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.title("K-Means")

    plt.show() # i know, i know - i dont really need this... but just let it be
```

```python
show_graph()
```

![K-Means_large plot 1](assets/K-Means_large/plot_01.png)

```python
def calculate_distance(point, centroid):
    x_distance = point[0] - centroid[0]
    y_distance = point[1] - centroid[1]

    return (x_distance**2 + y_distance**2)**0.5
```

```python
def assignment():
    nearest_index = []
    
    for point in X:
        nearest_centroid = 0
        min_distance = calculate_distance(point, centroids[0])
    
        for i in range(1, K):
            distance = calculate_distance(point, centroids[i])
    
            if distance < min_distance:
                min_distance = distance
                nearest_centroid = i
    
        nearest_index.append(nearest_centroid)

    colormap = plt.colormaps["rainbow"].resampled(K) # that's better than an if-else statement
    points_colors = [colormap(i) for i in nearest_index]
    centroids_colors = [
        tuple(0.60 + channel * 0.40 for channel in colormap(i)[:3])
        for i in range(K)
    ]

    show_graph(points_colors=points_colors, centroids_colors=centroids_colors)
    return nearest_index
```

```python
def update(nearest_index):
    new_centroids = []

    for i in range(K):
        cluster_points = []

        for j in range(len(X)):
            if nearest_index[j] == i:
                cluster_points.append(X[j])

        x_sum = 0
        y_sum = 0

        for point in cluster_points:
            x_sum += point[0]
            y_sum += point[1]

        new_x = x_sum / len(cluster_points)
        new_y = y_sum / len(cluster_points)

        new_centroids.append([new_x, new_y])

    return new_centroids
```

```python
max_iterations=100

for iteration in range(max_iterations):
    nearest_index = assignment()

    new_centroids = update(nearest_index)

    if np.allclose(centroids, new_centroids):
        centroids = new_centroids
        break

    centroids = new_centroids
```

![K-Means_large plot 2](assets/K-Means_large/plot_02.png)

![K-Means_large plot 3](assets/K-Means_large/plot_03.png)

![K-Means_large plot 4](assets/K-Means_large/plot_04.png)

![K-Means_large plot 5](assets/K-Means_large/plot_05.png)

![K-Means_large plot 6](assets/K-Means_large/plot_06.png)

![K-Means_large plot 7](assets/K-Means_large/plot_07.png)

![K-Means_large plot 8](assets/K-Means_large/plot_08.png)

![K-Means_large plot 9](assets/K-Means_large/plot_09.png)

![K-Means_large plot 10](assets/K-Means_large/plot_10.png)

![K-Means_large plot 11](assets/K-Means_large/plot_11.png)

![K-Means_large plot 12](assets/K-Means_large/plot_12.png)

![K-Means_large plot 13](assets/K-Means_large/plot_13.png)

![K-Means_large plot 14](assets/K-Means_large/plot_14.png)

![K-Means_large plot 15](assets/K-Means_large/plot_15.png)

![K-Means_large plot 16](assets/K-Means_large/plot_16.png)

![K-Means_large plot 17](assets/K-Means_large/plot_17.png)

![K-Means_large plot 18](assets/K-Means_large/plot_18.png)

</details>

<details>
<summary><strong>FCM.ipynb</strong></summary>

[Open FCM.ipynb](FCM.ipynb)

```python
%pip install -q seaborn

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
```

```python
import pandas as pd
from pyodide.http import open_url

url = "https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv"
data = pd.read_csv(open_url(url))
data.head(5)
#there we go, there is our data
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>longitude</th>
      <th>latitude</th>
      <th>housing_median_age</th>
      <th>total_rooms</th>
      <th>total_bedrooms</th>
      <th>population</th>
      <th>households</th>
      <th>median_income</th>
      <th>median_house_value</th>
      <th>ocean_proximity</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>-122.23</td>
      <td>37.88</td>
      <td>41.0</td>
      <td>880.0</td>
      <td>129.0</td>
      <td>322.0</td>
      <td>126.0</td>
      <td>8.3252</td>
      <td>452600.0</td>
      <td>NEAR BAY</td>
    </tr>
    <tr>
      <th>1</th>
      <td>-122.22</td>
      <td>37.86</td>
      <td>21.0</td>
      <td>7099.0</td>
      <td>1106.0</td>
      <td>2401.0</td>
      <td>1138.0</td>
      <td>8.3014</td>
      <td>358500.0</td>
      <td>NEAR BAY</td>
    </tr>
    <tr>
      <th>2</th>
      <td>-122.24</td>
      <td>37.85</td>
      <td>52.0</td>
      <td>1467.0</td>
      <td>190.0</td>
      <td>496.0</td>
      <td>177.0</td>
      <td>7.2574</td>
      <td>352100.0</td>
      <td>NEAR BAY</td>
    </tr>
    <tr>
      <th>3</th>
      <td>-122.25</td>
      <td>37.85</td>
      <td>52.0</td>
      <td>1274.0</td>
      <td>235.0</td>
      <td>558.0</td>
      <td>219.0</td>
      <td>5.6431</td>
      <td>341300.0</td>
      <td>NEAR BAY</td>
    </tr>
    <tr>
      <th>4</th>
      <td>-122.25</td>
      <td>37.85</td>
      <td>52.0</td>
      <td>1627.0</td>
      <td>280.0</td>
      <td>565.0</td>
      <td>259.0</td>
      <td>3.8462</td>
      <td>342200.0</td>
      <td>NEAR BAY</td>
    </tr>
  </tbody>
</table>

```python
data=data.loc[:, ['latitude', 'longitude']]
plt.scatter(data.latitude, data.longitude)
```

```text
<matplotlib.collections.PathCollection at 0x63cce80>
```

![FCM plot 1](assets/FCM/plot_01.png)

```python
data=np.array(data)
```

```python
K=5
m=3
# m < 1 - behavior approaches Hard Clustering
# m = 2 - standard value, commonly used in FCM
# m > 2 - membership is distributed more evenly across clusters (принадлежность распределяется более равномерно между кластерами)

U=np.random.rand(data.shape[0],K) # membership of points
print(U)
U/=np.sum(U, axis=1)[:, np.newaxis]
print("---------------------")
print(U)
# сумма степеней принадлежности одного объекта ко всем кластерам должна равняться 1.
# Example:
# U = [
#     [0.2, 0.8], 0.2 + 0.8 = 1.0
#     [0.3, 0.3], 0.3 + 0.3 = 0.6 !!! - we need to normalize each row to 1 [0.3 / (summision of the row which is 0.6) 0.6 = 0.5]
#     [0.9, 0.1]  0.9 + 0.1 = 1.0
# ]
```

```text
[[0.14850134 0.31838807 0.04893063 0.95357801 0.16885896]
 [0.97844149 0.28195527 0.02460801 0.10227353 0.79463801]
 [0.7211447  0.6365159  0.1379493  0.99335193 0.89474045]
 ...
 [0.08303487 0.59782337 0.1246216  0.17959425 0.56255808]
 [0.42352398 0.39319369 0.809926   0.24778796 0.27565242]
 [0.20874321 0.92998377 0.90787732 0.22898319 0.46965838]]
---------------------
[[0.09064593 0.19434562 0.02986749 0.58206863 0.10307232]
 [0.44843218 0.12922369 0.01127816 0.04687326 0.36419271]
 [0.21312298 0.18811227 0.04076875 0.29356954 0.26442647]
 ...
 [0.05365285 0.3862826  0.08052404 0.11604453 0.36349599]
 [0.1969802  0.18287364 0.37669504 0.11524571 0.12820542]
 [0.07603807 0.33876156 0.33070893 0.08341081 0.17108063]]
```

```python
def calculate_centroids (data, K, U, m):
    Centroids=np.zeros((K, data.shape[1])) 
    for i in range (K):
        Centroids[i, :] = np.sum((U[:,i]**m)[:,np.newaxis]*data, axis=0)/np.sum(U[:, i]**m) # calculate cluster center
    return Centroids
```

```python
Centroids = calculate_centroids(data, K, U, m)
```

```python
U_new = np.zeros((data.shape[0], K))

for i in range(K): # calculate the distance of all points to each centre
    U_new[:, i] = np.linalg.norm(data - Centroids[i, :], axis=1)# distance of all points to the specified centre

print(U_new)
print("--------------")

U_new = (1 / U_new) ** (2/(m-1))
U_new = U_new / np.sum(U_new, axis=1)[:, np.newaxis]
print(U_new)
```

```text
[[3.50470799 3.50236011 3.53019082 3.44758558 3.46904939]
 [3.4841714  3.48179957 3.50962722 3.42704476 3.44855385]
 [3.49310356 3.49067599 3.51849579 3.43596853 3.45758154]
 ...
 [4.16074943 4.16282816 4.18834865 4.11033208 4.12169496]
 [4.20180673 4.20367657 4.22943375 4.15081034 4.16272934]
 [4.11400349 4.11598388 4.14161746 4.06331104 4.07493586]]
--------------
[[0.19919129 0.19932483 0.19775342 0.20249166 0.2012388 ]
 [0.1991863  0.19932198 0.19774157 0.2025066  0.20124354]
 [0.19918808 0.1993266  0.19775058 0.20250028 0.20123447]
 ...
 [0.19941561 0.19931603 0.19810156 0.20186165 0.20130514]
 [0.19941387 0.19932516 0.19811128 0.20186384 0.20128585]
 [0.1994052  0.19930926 0.19807568 0.20189291 0.20131696]]
```

```python
#same as above, just in func
def calculate_membership(data, Centroids, K, m):
    U_new = np.zeros((data.shape[0], K))
    
    for i in range(K):
        U_new[:, i] = np.linalg.norm(data - Centroids[i, :], axis=1)
    
    U_new = (1 / U_new) ** (2/(m-1))
    U_new = U_new / np.sum(U_new, axis=1)[:, np.newaxis]
    return U_new
```

```python
labels=np.argmax(U_new, axis=1) 
# найти к какому кластеру больше всего принаджелит точка 
# np.argmax([0.2, 0.7, 0.1]) = 1 (which means index 1, so method tells us the index of the biggest value in the row)
labels
```

```text
array([3, 3, 3, ..., 3, 3, 3], shape=(20640,))
```

```python
sns.scatterplot(x=data[:,0], y=data[:,1], hue=labels, palette='nipy_spectral')
```

```text
<Axes: >
```

![FCM plot 2](assets/FCM/plot_02.png)

```python
max_iteration = 100000 # there is no big difference btw 100 and 10000
for iteration in range (max_iteration):
    Centroids = calculate_centroids(data, K, U, m)
    U_new = calculate_membership(data, Centroids, K, m)

    if np.linalg.norm (U_new - U) <= 0.00001:
        break
    U=U_new

    labels=np.argmax(U_new, axis=1) 

sns.scatterplot(x=data[:,0], y=data[:,1], hue=labels, palette='nipy_spectral')
```

```text
<Axes: >
```

![FCM plot 3](assets/FCM/plot_03.png)

</details>

<details>
<summary><strong>FCM_iris.ipynb</strong></summary>

[Open FCM_iris.ipynb](FCM_iris.ipynb)

```python
%pip install -q seaborn

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
```

```python
raw_data = np.loadtxt("iris.csv", delimiter=",", skiprows=1) # [5.1, 3.5, 1.4, 0.2, 0]
print(data.shape)

data = raw_data[:, :4]
type_data = raw_data[:, 4].astype(int)

print(data.shape)
print(type_data.shape)

#there we go, there is our data
```

```text
(150, 4)
(150, 4)
(150,)
```

```python
data=np.array(data)
```

```python
K=3
m=2
# m < 1 - behavior approaches Hard Clustering
# m = 2 - standard value, commonly used in FCM
# m > 2 - membership is distributed more evenly across clusters (принадлежность распределяется более равномерно между кластерами)

U=np.random.rand(data.shape[0],K) # membership of points
#print(U)
U/=np.sum(U, axis=1)[:, np.newaxis]
# print("---------------------")
# print(U)
# сумма степеней принадлежности одного объекта ко всем кластерам должна равняться 1.
# Example:
# U = [
#     [0.2, 0.8], 0.2 + 0.8 = 1.0
#     [0.3, 0.3], 0.3 + 0.3 = 0.6 !!! - we need to normalize each row to 1 [0.3 / (summision of the row which is 0.6) 0.6 = 0.5]
#     [0.9, 0.1]  0.9 + 0.1 = 1.0
# ]
```

```python
def calculate_centroids (data, K, U, m):
    Centroids=np.zeros((K, data.shape[1])) 
    for i in range (K):
        Centroids[i, :] = np.sum((U[:,i]**m)[:,np.newaxis]*data, axis=0)/np.sum(U[:, i]**m) # calculate cluster center
    return Centroids
```

```python
Centroids = calculate_centroids(data, K, U, m)
```

```python
U_new = np.zeros((data.shape[0], K))

for i in range(K): # calculate the distance of all points to each centre
    U_new[:, i] = np.linalg.norm(data - Centroids[i, :], axis=1)# distance of all points to the specified centre

#print(U_new)
#print("--------------")

U_new = (1 / U_new) ** (2/(m-1))
U_new = U_new / np.sum(U_new, axis=1)[:, np.newaxis]
#print(U_new)
```

```python
#same as above, just in func
def calculate_membership(data, Centroids, K, m):
    U_new = np.zeros((data.shape[0], K))
    
    for i in range(K):
        U_new[:, i] = np.linalg.norm(data - Centroids[i, :], axis=1)
    
    U_new = (1 / U_new) ** (2/(m-1))
    U_new = U_new / np.sum(U_new, axis=1)[:, np.newaxis]
    return U_new
```

```python
labels=np.argmax(U_new, axis=1) 
# найти к какому кластеру больше всего принаджелит точка 
# np.argmax([0.2, 0.7, 0.1]) = 1 (which means index 1, so method tells us the index of the biggest value in the row)
labels
```

```text
array([2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
       2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
       2, 2, 2, 2, 2, 2, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 2, 0, 0, 0, 2, 0,
       0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 2, 0, 0, 0, 0, 0, 0,
       0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
       0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
       0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
```

```python
sns.scatterplot(x=data[:,0], y=data[:,1], hue=labels, palette='nipy_spectral')
```

```text
<Axes: >
```

![FCM_iris plot 1](assets/FCM_iris/plot_01.png)

```python
max_iteration = 100 # there is no big difference btw 100 and 10000
for iteration in range (max_iteration):
    Centroids = calculate_centroids(data, K, U, m)
    U_new = calculate_membership(data, Centroids, K, m)

    if np.linalg.norm (U_new - U) <= 0.00001:
        break
    U=U_new

    labels=np.argmax(U_new, axis=1) 

sns.scatterplot(x=data[:,0], y=data[:,1], hue=labels, palette='nipy_spectral') # i know iris is 4D.. just wanted to check
```

```text
<Axes: >
```

![FCM_iris plot 2](assets/FCM_iris/plot_02.png)

```python
values = pd.crosstab(type_data, labels)
accuracy = (values.loc[0, 2] + values.loc[1, 1] + values.loc[2, 0]) / 150
print(values)
print("-----------------")
print("accuracy =", round(accuracy, 3)*100, "%")
```

```text
col_0   0   1   2
row_0            
0       0   0  50
1       3  47   0
2      37  13   0
-----------------
accuracy = 89.3 %
```

```python
print('''---Różnica pomiędzy FCM a WTA---

WTA działa podobnie jak K-Means. Różnica jest taka, że centroid nie przesuwa się do średniej z punktów w grupie, 
    tylko za każdym razem trochę w stronę jednego, aktualnego punktu.
FCM też działa podobnie do K-Means. Różnica polega na tym, że każdy punkt należy do wszystkich grup w różnym stopniu (bo algorytm należy do Soft Clustering),
    a centroidy przesuwają się w zależności od stopnia przynależności punktów do poszczególnych grup.

WTA to Hard Clustering. FCM to Soft Clustering

---Wniosel---
Na podstawie tego, co napisałem powyżej, mogę stwierdzić, że różnicą powiędzy FCM a WTA jest to, że WTA przypisuje każdy punkt tylko do jednej grupy, 
    natomiast FCM pozwala punktom należeć do kilku grup jednocześnie, z różnym stopniem przynależności.

''')
```

```text
---Różnica pomiędzy FCM a WTA---

WTA działa podobnie jak K-Means. Różnica jest taka, że centroid nie przesuwa się do średniej z punktów w grupie, 
    tylko za każdym razem trochę w stronę jednego, aktualnego punktu.
FCM też działa podobnie do K-Means. Różnica polega na tym, że każdy punkt należy do wszystkich grup w różnym stopniu (bo algorytm należy do Soft Clustering),
    a centroidy przesuwają się w zależności od stopnia przynależności punktów do poszczególnych grup.

WTA to Hard Clustering. FCM to Soft Clustering

---Wniosel---
Na podstawie tego, co napisałem powyżej, mogę stwierdzić, że różnicą powiędzy FCM a WTA jest to, że WTA przypisuje każdy punkt tylko do jednej grupy, 
    natomiast FCM pozwala punktom należeć do kilku grup jednocześnie, z różnym stopniem przynależności.
```

</details>

<details>
<summary><strong>wta_wtm.ipynb</strong></summary>

[Open wta_wtm.ipynb](wta_wtm.ipynb)

```python
from math import exp, hypot
import matplotlib.pyplot as plt
```

```python
plt.style.use("dark_background")
```

```python
def show_graph(stacje, tryb):

    plt.figure()

    plt.scatter(
        [point[0] for point in PUNKTY],
        [point[1] for point in PUNKTY],
        s=10,
        color="green",
    )

    plt.scatter(
        [station[0] for station in START],
        [station[1] for station in START],
        s=100,
        color="gray",
        marker="x",
    )

    if tryb == "WTM":
        plt.plot(
            [station[0] for station in stacje],
            [station[1] for station in stacje],
            color="red",
            alpha=0.5,
        )

    plt.scatter(
        [station[0] for station in stacje],
        [station[1] for station in stacje],
        s=100,
        color="red",
        marker="x",
    )

    plt.xlabel("X")
    plt.ylabel("Y")
    plt.title(tryb)
    plt.axis("equal")

    plt.show()
```

```python
PUNKTY = [(20, 20), (105, 70), (185, 25),
          (10, 35), (95, 85), (200, 30),
          (30, 25), (110, 85), (175, 40),
          (20, 40), (90, 75), (190, 45)]
START = [(10, 10), (100, 50), (180, 10)]
EPOKI = 100


def odleglosc(a, b):
    return hypot(a[0] - b[0], a[1] - b[1])


def zwyciezca(punkt, stacje):
    return min(range(len(stacje)), key=lambda i: odleglosc(punkt, stacje[i]))


def trenuj(tryb):
    stacje = START.copy()
    for epoka in range(EPOKI):
        postep = epoka / (EPOKI - 1)
        alfa = 0.5 * (0.02 / 0.5) ** postep
        sigma = 1.0 * (0.2 / 1.0) ** postep
        for punkt in PUNKTY:
            k = zwyciezca(punkt, stacje)
            for i, (x, y) in enumerate(stacje):
                if tryb == "WTA" and i != k:
                    continue
                # Odległość na mapie neuronów 0--1--2 to |i-k|.
                h = 1.0 if tryb == "WTA" else exp(-(i-k)**2 / (2*sigma**2))
                stacje[i] = (x + alfa*h*(punkt[0]-x),
                             y + alfa*h*(punkt[1]-y))
    return stacje

if __name__ == "__main__":
    for tryb in ("WTA", "WTM"):
        stacje = trenuj(tryb)
        print(tryb)
        suma = 0.0
        for i, (x, y) in enumerate(stacje):
            grupa = [p for p in PUNKTY if zwyciezca(p, stacje) == i]
            suma += sum(odleglosc(p, (x, y)) for p in grupa)
            print(f"Stacja {i+1}: ({x:.2f}, {y:.2f}) m, punkty: {grupa}")
        print(f"Średnia odległość do najbliższej stacji: {suma/len(PUNKTY):.2f} m\n")

        show_graph(stacje, tryb)

    print("\n\n\tZielony — punkty wyjściowe PUNKTY. \n\tSzary — pozycje początkowe neuronów (stacji) START. \n\tCzerwony — pozycje końcowe stacje KONIEC. \n\tCzerwona linia w WTM — połączenie między sąsiednimi neuronami.\n")
    print('''---Cel zadania---
Trzeba znaleźć trzy najlepsze miejsca na stacje rowerowe dla studentów na kampusie, używając algorytmów WTA i WTM.
Technicznie chodzi o podział 12 punktów wejściowych na trzy grupy.

---Opis algorytmów---
Moim zdaniem WTA i WTM to w sumie uproszczone wersje znanych mi już K-Means i SOM.
WTA działa podobnie jak K-Means. Różnica jest taka, że centroid nie przesuwa się do średniej z punktów w grupie, tylko za każdym razem trochę w stronę jednego, aktualnego punktu.
WTM i SOM różnią się jeszcze mniej. WTM to właściwie prostsza w implementacji wersja SOM, działająca na tej samej zasadzie: kiedy przesuwamy zwycięski neuron, pozostałe też się przesuwają, a o ile - zależy od ich odległości od zwycięzcy.

---Wnioski---
Na obu wykresach widać, że stacje (czyli centroidy w WTA i neurony w WTM) trafiły w dobre miejsca - każda jest mniej więcej w środku jednej z trzech największych grup punktów.
Oba algorytmy dobrze poradziły sobie z zadaniem.''')
    
```

```text
WTA
Stacja 1: (20.07, 30.18) m, punkty: [(20, 20), (10, 35), (30, 25), (20, 40)]
Stacja 2: (99.89, 78.80) m, punkty: [(105, 70), (95, 85), (110, 85), (90, 75)]
Stacja 3: (187.46, 35.25) m, punkty: [(185, 25), (200, 30), (175, 40), (190, 45)]
Średnia odległość do najbliższej stacji: 10.87 m
```

![wta_wtm plot 1](assets/wta_wtm/plot_01.png)

```text
WTM
Stacja 1: (20.13, 30.21) m, punkty: [(20, 20), (10, 35), (30, 25), (20, 40)]
Stacja 2: (99.90, 78.74) m, punkty: [(105, 70), (95, 85), (110, 85), (90, 75)]
Stacja 3: (187.41, 35.27) m, punkty: [(185, 25), (200, 30), (175, 40), (190, 45)]
Średnia odległość do najbliższej stacji: 10.87 m
```

![wta_wtm plot 2](assets/wta_wtm/plot_02.png)

```text


	Zielony — punkty wyjściowe PUNKTY. 
	Szary — pozycje początkowe neuronów (stacji) START. 
	Czerwony — pozycje końcowe stacje KONIEC. 
	Czerwona linia w WTM — połączenie między sąsiednimi neuronami.

---Cel zadania---
Trzeba znaleźć trzy najlepsze miejsca na stacje rowerowe dla studentów na kampusie, używając algorytmów WTA i WTM.
Technicznie chodzi o podział 12 punktów wejściowych na trzy grupy.

---Opis algorytmów---
Moim zdaniem WTA i WTM to w sumie uproszczone wersje znanych mi już K-Means i SOM.
WTA działa podobnie jak K-Means. Różnica jest taka, że centroid nie przesuwa się do średniej z punktów w grupie, tylko za każdym razem trochę w stronę jednego, aktualnego punktu.
WTM i SOM różnią się jeszcze mniej. WTM to właściwie prostsza w implementacji wersja SOM, działająca na tej samej zasadzie: kiedy przesuwamy zwycięski neuron, pozostałe też się przesuwają, a o ile - zależy od ich odległości od zwycięzcy.

---Wnioski---
Na obu wykresach widać, że stacje (czyli centroidy w WTA i neurony w WTM) trafiły w dobre miejsca - każda jest mniej więcej w środku jednej z trzech największych grup punktów.
Oba algorytmy dobrze poradziły sobie z zadaniem.
```

</details>

<details>
<summary><strong>PCA.ipynb</strong></summary>

[Open PCA.ipynb](PCA.ipynb)

```python
import numpy as np
import matplotlib.pyplot as plt

plt.style.use("dark_background")

X = np.array([
    [10, 2],
    [11, 3],
    [12, 5],
    [13, 6],
    [14, 6],
    [15, 8],
    [16, 9],
    [17, 10],
])
```

```python
def show_graph(data, title, center=[0,0], eigenvectors=None, projected_points=None):

    plt.figure()

    plt.scatter(
        [point[0] for point in data],
        [point[1] for point in data],
        s=40,
        color="green"
    )

    plt.scatter(
        center[0],
        center[1],
        s=100,
        color="red",
        marker="x"
    )

    if eigenvectors is not None:

        pc1 = eigenvectors[:, 1]
        pc2 = eigenvectors[:, 0]

        scale = 5

        plt.plot(
            [-pc1[0] * scale, pc1[0] * scale],
            [-pc1[1] * scale, pc1[1] * scale],
            color="orange",
            label="PC1"
        )

        plt.plot(
            [-pc2[0] * scale, pc2[0] * scale],
            [-pc2[1] * scale, pc2[1] * scale],
            color="cyan",
            label="PC2"
        )

        plt.legend()

    if projected_points is not None:

        plt.scatter(
            [point[0] for point in projected_points],
            [point[1] for point in projected_points],
            s=40,
            color="yellow",
            marker="o",
            label="Projected Data"
        )
    
        for i in range(len(data)):
    
            plt.plot(
                [data[i][0], projected_points[i][0]],
                [data[i][1], projected_points[i][1]],
                color="gray",
                alpha=0.4
            )

    if eigenvectors is not None or projected_points is not None:
        plt.legend()

    plt.axhline(0, color="gray", alpha=0.4)
    plt.axvline(0, color="gray", alpha=0.4)

    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.title(title)

    plt.axis("equal")
    plt.show()
```

```python
x_sum = 0
y_sum = 0

for point in X:
    x_sum += point[0]
    y_sum += point[1]

mean_x = x_sum / len(X)
mean_y = y_sum / len(X)

X_centered = []

for point in X:
    new_x = point[0] - mean_x
    new_y = point[1] - mean_y

    X_centered.append([new_x, new_y])

show_graph(X, "Data before", [mean_x, mean_y])
show_graph(X_centered, "Data after - centered")
```

![PCA plot 1](assets/PCA/plot_01.png)

![PCA plot 2](assets/PCA/plot_02.png)

```python
x_sum = 0
y_sum = 0
xy_sum = 0

for point in X_centered:
    x_sum += point[0] ** 2
    y_sum += point[1] ** 2
    xy_sum += point[0] * point[1]

variance_x = x_sum / (len(X_centered) - 1)
variance_y = y_sum / (len(X_centered) - 1)
covariance_xy = xy_sum / (len(X_centered) - 1)

print(variance_x)
print(variance_y)
print(covariance_xy)
```

```text
6.0
7.839285714285714
6.785714285714286
```

```python
covariance_matrix = [
    [variance_x, covariance_xy],
    [covariance_xy, variance_y]
]

print(covariance_matrix)
```

```text
[[np.float64(6.0), np.float64(6.785714285714286)], [np.float64(6.785714285714286), np.float64(7.839285714285714)]]
```

```python
eigenvalues, eigenvectors = np.linalg.eigh(covariance_matrix) # just some tricky np function which basically calculates the lines for variance x and y (eigenvectors) 
# and the spread of the data along each direction (eigenvalues)

print(eigenvalues)
print(eigenvectors)
show_graph(X_centered, "Centered Data", [0,0], eigenvectors)
```

```text
[ 0.07189422 13.76739149]
[[-0.75309315  0.65791391]
 [ 0.65791391  0.75309315]]
```

![PCA plot 3](assets/PCA/plot_03.png)

```python
K = 1

components = []

for i in range(K): # choosing a direction
    index = len(eigenvalues) - 1 - i
    components.append(eigenvectors[:, index])

print(components)
```

```text
[array([0.65791391, 0.75309315])]
```

```python
X_transformed = []

for point in X_centered:

    new_value = (
        point[0] * components[0][0] +
        point[1] * components[0][1]
    )

    X_transformed.append([new_value])

print("Original:")
print(X_centered)

print("Transformed:") # finnaly the end of algorithm - we got 1 from 2
print(X_transformed)
```

```text
Original:
[[np.float64(-3.5), np.float64(-4.125)], [np.float64(-2.5), np.float64(-3.125)], [np.float64(-1.5), np.float64(-1.125)], [np.float64(-0.5), np.float64(-0.125)], [np.float64(0.5), np.float64(-0.125)], [np.float64(1.5), np.float64(1.875)], [np.float64(2.5), np.float64(2.875)], [np.float64(3.5), np.float64(3.875)]]
Transformed:
[[np.float64(-5.409207913440179)], [np.float64(-3.998200856984499)], [np.float64(-1.8341006551763392)], [np.float64(-0.42309359872065966)], [np.float64(0.23482031238253964)], [np.float64(2.3989205141906993)], [np.float64(3.809927570646379)], [np.float64(5.220934627102059)]]
```

```python
projected_points = []

for point in X_transformed:

    new_x = point[0] * components[0][0]
    new_y = point[0] * components[0][1]

    projected_points.append([new_x, new_y])

show_graph(
    X_centered,
    "Projection onto PC1",
    [0, 0],
    eigenvectors,
    projected_points
)
```

![PCA plot 4](assets/PCA/plot_04.png)

</details>

<details>
<summary><strong>SOM.ipynb</strong></summary>

[Open SOM.ipynb](SOM.ipynb)

```python
import numpy as np
import matplotlib.pyplot as plt

plt.style.use("dark_background")

X = np.array([
    [1, 1],
    [1, 2],
    [2, 1],
    [8, 8],
    [9, 8],
])

ROWS = 3
COLS = 3

neurons = np.zeros((ROWS, COLS, 2)) # "zeros" it reminded me of Unity and its Vector3.zero... truly, those were the days

feature_min = X.min(axis=0) # 0 for vertical, 1 for horizontal
feature_max = X.max(axis=0)

print(feature_min, feature_max)

for row in range(ROWS):
    for col in range(COLS):
        neurons[row][col] = np.random.uniform(
            feature_min,
            feature_max
        ) # np.random.uniform(low, high, size)
```

```text
[1 1] [9 8]
```

```python
def calculate_distance(point, centroid): # "I stole your code. It's not my code" — that's how i'm feeling every time i copy-paste my own code 
    x_distance = point[0] - centroid[0]
    y_distance = point[1] - centroid[1]

    return (x_distance**2 + y_distance**2)**0.5
```

```python
def bmu(point):
    winner_row = 0
    winner_col = 0

    min_distance = calculate_distance(point, neurons[0][0])

    for row in range(ROWS):
        for col in range(COLS):

            distance = calculate_distance(
                point,
                neurons[row][col]
            )

            if distance < min_distance:
                min_distance = distance
                winner_row = row
                winner_col = col

    return winner_row, winner_col
```

```python
point = X[0]

row, col = bmu(point)
print(neurons)
print(row, col)
print(neurons[row][col])
```

```text
[[[3.03636153 7.59511361]
  [3.69974767 3.43297633]
  [4.65851187 5.22921218]]

 [[6.51664758 7.34693882]
  [1.37743192 6.8600584 ]
  [6.72882071 2.19389646]]

 [[2.23326514 7.13829305]
  [1.98395214 3.05650932]
  [4.44045133 7.57555145]]]
2 1
[1.98395214 3.05650932]
```

```python
def show_graph():

    plt.figure()

    plt.scatter(
        [pair[0] for pair in X],
        [pair[1] for pair in X],
        s=20,
        color="green",
    )

    neuron_x = []
    neuron_y = []

    for row in range(ROWS):
        for col in range(COLS):
            neuron_x.append(neurons[row][col][0])
            neuron_y.append(neurons[row][col][1])

    plt.scatter(
        neuron_x,
        neuron_y,
        s=100,
        color="red",
        marker="x",
    )

    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.title("SOM")

    plt.show()
```

```python
show_graph()
```

![SOM plot 1](assets/SOM/plot_01.png)

```python
def calculate_grid_distance(row, col, winner_row, winner_col):

    row_distance = row - winner_row
    col_distance = col - winner_col

    return np.sqrt(
        row_distance ** 2 + col_distance ** 2
    )
```

```python
distance = calculate_grid_distance(0, 0, 0, 1)

print(distance)
```

```text
1.0
```

```python
def calculate_influence(distance, neighborhood_width):

    return np.exp(
        -(distance ** 2) / (2 * neighborhood_width ** 2) # im not sure i understood the Gaussian function so, future me, learn it
    )
```

```python
neighborhood_width = 1.0 # yea, i know, i know - it should be sigma.. just let it be (ширина области соседства)

print(calculate_influence(0, neighborhood_width))
print(calculate_influence(1, neighborhood_width))
print(calculate_influence(2, neighborhood_width))
```

```text
1.0
0.6065306597126334
0.1353352832366127
```

```python
def update_neurons(point, winner_row, winner_col, learning_rate, neighborhood_width):

    for row in range(ROWS):
        for col in range(COLS):

            distance = calculate_grid_distance(
                row, col,
                winner_row, winner_col
            )

            influence = calculate_influence(
                distance,
                neighborhood_width
            )

            for feature in range(len(point)): # it makes the neuron closer

                neurons[row][col][feature] += (
                    learning_rate *
                    influence *
                    (point[feature] - neurons[row][col][feature])
                )
```

```python
point = X[0]

winner_row, winner_col = bmu(point)

learning_rate = 0.5
neighborhood_width = 1.0

update_neurons(
    point,
    winner_row,
    winner_col,
    learning_rate,
    neighborhood_width
)

show_graph()
```

![SOM plot 2](assets/SOM/plot_02.png)

```python
max_iterations = 10

start_learning_rate = 0.5
end_learning_rate = 0.05

start_neighborhood_width = 2.0
end_neighborhood_width = 0.5

for i in range(max_iterations):

    progress = i / (max_iterations - 1)

    learning_rate = start_learning_rate + (
        end_learning_rate - start_learning_rate
    ) * progress
    neighborhood_width = start_neighborhood_width + (
        end_neighborhood_width - start_neighborhood_width
    ) * progress


    for point in X:

        winner_row, winner_col = bmu(point)

        update_neurons(
            point,
            winner_row,
            winner_col,
            learning_rate,
            neighborhood_width
        )

        show_graph()
```

![SOM plot 3](assets/SOM/plot_03.png)

![SOM plot 4](assets/SOM/plot_04.png)

![SOM plot 5](assets/SOM/plot_05.png)

![SOM plot 6](assets/SOM/plot_06.png)

![SOM plot 7](assets/SOM/plot_07.png)

![SOM plot 8](assets/SOM/plot_08.png)

![SOM plot 9](assets/SOM/plot_09.png)

![SOM plot 10](assets/SOM/plot_10.png)

![SOM plot 11](assets/SOM/plot_11.png)

![SOM plot 12](assets/SOM/plot_12.png)

![SOM plot 13](assets/SOM/plot_13.png)

![SOM plot 14](assets/SOM/plot_14.png)

![SOM plot 15](assets/SOM/plot_15.png)

![SOM plot 16](assets/SOM/plot_16.png)

![SOM plot 17](assets/SOM/plot_17.png)

![SOM plot 18](assets/SOM/plot_18.png)

![SOM plot 19](assets/SOM/plot_19.png)

![SOM plot 20](assets/SOM/plot_20.png)

![SOM plot 21](assets/SOM/plot_21.png)

![SOM plot 22](assets/SOM/plot_22.png)

![SOM plot 23](assets/SOM/plot_23.png)

![SOM plot 24](assets/SOM/plot_24.png)

![SOM plot 25](assets/SOM/plot_25.png)

![SOM plot 26](assets/SOM/plot_26.png)

![SOM plot 27](assets/SOM/plot_27.png)

![SOM plot 28](assets/SOM/plot_28.png)

![SOM plot 29](assets/SOM/plot_29.png)

![SOM plot 30](assets/SOM/plot_30.png)

![SOM plot 31](assets/SOM/plot_31.png)

![SOM plot 32](assets/SOM/plot_32.png)

![SOM plot 33](assets/SOM/plot_33.png)

![SOM plot 34](assets/SOM/plot_34.png)

![SOM plot 35](assets/SOM/plot_35.png)

![SOM plot 36](assets/SOM/plot_36.png)

![SOM plot 37](assets/SOM/plot_37.png)

![SOM plot 38](assets/SOM/plot_38.png)

![SOM plot 39](assets/SOM/plot_39.png)

![SOM plot 40](assets/SOM/plot_40.png)

![SOM plot 41](assets/SOM/plot_41.png)

![SOM plot 42](assets/SOM/plot_42.png)

![SOM plot 43](assets/SOM/plot_43.png)

![SOM plot 44](assets/SOM/plot_44.png)

![SOM plot 45](assets/SOM/plot_45.png)

![SOM plot 46](assets/SOM/plot_46.png)

![SOM plot 47](assets/SOM/plot_47.png)

![SOM plot 48](assets/SOM/plot_48.png)

![SOM plot 49](assets/SOM/plot_49.png)

![SOM plot 50](assets/SOM/plot_50.png)

![SOM plot 51](assets/SOM/plot_51.png)

![SOM plot 52](assets/SOM/plot_52.png)

</details>

<details>
<summary><strong>SOM_isis.ipynb</strong></summary>

[Open SOM_isis.ipynb](SOM_isis.ipynb)

```python
import numpy as np
import matplotlib.pyplot as plt

plt.style.use("dark_background")


# 1 data 
print("-------dataaa-------")
data = np.loadtxt("iris.csv", delimiter=",", skiprows=1) # [5.1, 3.5, 1.4, 0.2, 0]
print(data.shape)
X = data[:, :4] # [rows, columns (0-3: 0 >= col < 4)]
print(X.shape)
y = data[:, 4].astype(int)
print(y.shape)
print(y)

# 2 data needs randomization
print("\n-------randooom-------")
np.random.seed(42)

indices = np.random.permutation(len(X)) # 150 numbers in random order
X_shuffled = X[indices]
y_shuffled = y[indices]

split_index = int(0.8 * len(X))  # 120

X_train = X_shuffled[:split_index] # rows 0..119
y_train = y_shuffled[:split_index]
X_test  = X_shuffled[split_index:] # rows 120..149
y_test  = y_shuffled[split_index:]

print(X_train.shape, X_test.shape) # (120, 4) (30, 4)
print(np.bincount(y_test))
```

```text
-------dataaa-------
(150, 5)
(150, 4)
(150,)
[0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
 0 0 0 0 0 0 0 0 0 0 0 0 0 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1
 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 2 2 2 2 2 2 2 2 2 2 2
 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2
 2 2]

-------randooom-------
(120, 4) (30, 4)
[ 7 11 12]
```

```python
# 3 data needs standartization 
mean = X_train.mean(axis=0) # mean of each column
std = X_train.std(axis=0, ddof=1) # standard deviation of each column, divided by m-1

X_train_std = (X_train - mean) / std
X_test_std = (X_test - mean) / std

print(X_train_std.mean(axis=0))
print(X_train_std.std(axis=0, ddof=1))
print(X_test_std.mean(axis=0)) 
```

```text
[-3.78401014e-16  1.91328435e-15 -1.30913798e-16 -1.54043445e-16]
[1. 1. 1. 1.]
[ 0.24070039 -0.19008901  0.24884759  0.17265405]
```

```python
def calculate_distance(point, neuron): # now thats finnaly a new func and not the one from my k-means
    return np.sqrt(np.sum((point - neuron) ** 2))
```

```python
# and we need neurones field
ROWS = 7 
COLS = 7
FEATURES = X_train_std.shape[1]

neurons = np.zeros((ROWS, COLS, FEATURES))

feature_min = X_train_std.min(axis=0)
feature_max = X_train_std.max(axis=0)

for row in range(ROWS):
    for col in range(COLS):
        neurons[row][col] = np.random.uniform(feature_min, feature_max)
```

```python
def bmu(point):
    winner_row = 0
    winner_col = 0

    min_distance = calculate_distance(point, neurons[0][0])

    for row in range(ROWS):
        for col in range(COLS):

            distance = calculate_distance(
                point,
                neurons[row][col]
            )

            if distance < min_distance:
                min_distance = distance
                winner_row = row
                winner_col = col

    return winner_row, winner_col
```

```python
def calculate_grid_distance(row, col, winner_row, winner_col):

    row_distance = row - winner_row
    col_distance = col - winner_col

    return np.sqrt(
        row_distance ** 2 + col_distance ** 2
    )
```

```python
distance = calculate_grid_distance(0, 0, 0, 1)

print(distance)
```

```text
1.0
```

```python
def calculate_influence(distance, neighborhood_width):

    return np.exp(
        -(distance ** 2) / (2 * neighborhood_width ** 2) # im not sure i understood the Gaussian function so, future me, learn it
    )
```

```python
neighborhood_width = 1.0 # yea, i know, i know - it should be sigma.. just let it be (ширина области соседства)

print(calculate_influence(0, neighborhood_width))
print(calculate_influence(1, neighborhood_width))
print(calculate_influence(2, neighborhood_width))
```

```text
1.0
0.6065306597126334
0.1353352832366127
```

```python
def update_neurons(point, winner_row, winner_col, learning_rate, neighborhood_width):

    for row in range(ROWS):
        for col in range(COLS):

            distance = calculate_grid_distance(
                row, col,
                winner_row, winner_col
            )

            influence = calculate_influence(
                distance,
                neighborhood_width
            )

            for feature in range(len(point)): # it makes the neuron closer

                neurons[row][col][feature] += (
                    learning_rate *
                    influence *
                    (point[feature] - neurons[row][col][feature])
                )
```

```python
# 4 let it learn
epochs = 100

start_learning_rate = 0.5
end_learning_rate = 0.01

start_neighborhood_width = 3.5
end_neighborhood_width = 0.5

errors = []

for epoch in range(epochs):
    progress = epoch / (epochs - 1)

    learning_rate = start_learning_rate + (end_learning_rate - start_learning_rate) * progress
    neighborhood_width = start_neighborhood_width + (end_neighborhood_width - start_neighborhood_width) * progress

    order = np.random.permutation(len(X_train_std))
    for i in order:
        point = X_train_std[i]
        winner_row, winner_col = bmu(point)
        update_neurons(point, winner_row, winner_col, learning_rate, neighborhood_width)

    total = 0
    for point in X_train_std:
        r, c = bmu(point)
        total += calculate_distance(point, neurons[r][c])
    errors.append(total / len(X_train_std))

plt.plot(errors)
plt.xlabel("Epoch")
plt.ylabel("Quantization error")
plt.show()
```

![SOM_isis plot 1](assets/SOM_isis/plot_01.png)

```python
# where the neurons ended up
votes = np.zeros((ROWS, COLS, 3), dtype=int)

for point, species in zip(X_train_std, y_train):
    r, c = bmu(point)
    votes[r][c][species] += 1

labels = np.full((ROWS, COLS), -1)

for r in range(ROWS):
    for c in range(COLS):
        if votes[r][c].sum() > 0:
            labels[r][c] = np.argmax(votes[r][c])

print(" setosa, empty space, versicolor, virginica")
print(labels)
```

```text
 setosa, empty space, versicolor, virginica
[[ 0  0 -1  1  1  1  1]
 [ 0  0 -1  1  1 -1  2]
 [ 0  0 -1  1  1  2  2]
 [ 0  0 -1  1  1  1  2]
 [ 0  0 -1  1  1  1  2]
 [ 0  0 -1  1  2  2  2]
 [ 0  0 -1 -1  2  2  2]]
```

```python
# Сlassify test flowers
def predict(point):
    best_label = -1
    min_distance = float("inf")
    for r in range(ROWS):
        for c in range(COLS):
            if labels[r][c] == -1: # there are empty neurons, as shown in the table above
                continue
            distance = calculate_distance(point, neurons[r][c])
            if distance < min_distance:
                min_distance = distance
                best_label = labels[r][c]
    return best_label

predictions = [predict(point) for point in X_test_std]

# compare
confusion = np.zeros((3, 3), dtype=int)
for true, pred in zip(y_test, predictions):
    confusion[true][pred] += 1
print(confusion)

# Metrics
print("Accuracy:", np.trace(confusion) / confusion.sum())

names = ["setosa", "versicolor", "virginica"]
f1_scores = []
for k in range(3):
    TP = confusion[k][k]
    FP = confusion[:, k].sum() - TP
    FN = confusion[k, :].sum() - TP
    precision = TP / (TP + FP) if TP + FP > 0 else 0
    recall = TP / (TP + FN) if TP + FN > 0 else 0
    f1 = 2 * TP / (2 * TP + FP + FN) if TP > 0 else 0
    f1_scores.append(f1)
    print(f"{names[k]:12} precision={precision:.2f} recall={recall:.2f} F1={f1:.2f}")

print("Macro-F1:", np.mean(f1_scores))

# Accuracy - какая доля всех предсказаний оказалась правильной
# precision - когда сеть говорит это Setosa, насколько часто она действительно права?
# recall - из всех настоящих Setosa сколько сеть смогла правильно распознать?
# F1 - объединяет два предыдущих показателя в один. Чем выше F1, тем лучше баланс между ними.
```

```text
[[ 7  0  0]
 [ 0 11  0]
 [ 0  3  9]]
Accuracy: 0.9
setosa       precision=1.00 recall=1.00 F1=1.00
versicolor   precision=0.79 recall=1.00 F1=0.88
virginica    precision=1.00 recall=0.75 F1=0.86
Macro-F1: 0.9123809523809524
```

</details>
