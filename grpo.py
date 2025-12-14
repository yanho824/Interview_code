# 假设 prompt 是输入，model 是策略模型，ref_model 是参考模型，reward_fn 是奖励函数
outputs = [model.generate(prompt) for _ in range(G)]           # 生成G个输出
rewards = torch.tensor([reward_fn(prompt, out) for out in outputs], dtype=torch.float)
adv = (rewards - rewards.mean()) / (rewards.std() + 1e-8)      # 计算组内标准化优势A_i
loss = 0.0
for i, out in enumerate(outputs):
    log_probs = model.log_probs(prompt, out)                  # 该输出序列中各token的对数概率
    loss_i = - adv[i] * log_probs.mean()                      # 每个token共享同一个Advantage
    loss += loss_i
# KL正则项：约束新旧策略分布不偏离
loss_kl = kl_divergence(model, ref_model, prompt, outputs)     # 计算KL(π_theta || π_ref)
loss += beta * loss_kl
optimizer.zero_grad()
loss.backward()
optimizer.step()
