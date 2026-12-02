import itertools
from agent import DQNAgent


configs={
    "lr": [0.001, 0.01, 0.1],
    "batch_size": [32, 64, 128],
    "target_update": [50,100,200]
}

for lr in configs["lr"]:
    for batch_size in configs["batch_size"]:
        for target_update in configs["target_update"]:
            print(f"Training with lr={lr}, batch_size={batch_size}, target_update={target_update}")
            # 在这里调用训练函数，传入当前的超参数组合
            agent=DQNAgent(4,2,lr=lr,batch_size=batch_size,target_update=target_update)
            # train(lr=lr, batch_size=batch_size, target_update=target_update)  