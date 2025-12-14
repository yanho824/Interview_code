# 假设 model 带有策略和价值头，ref_model 为冻结的参考模型用于计算KL，reward_model 为训练好的奖励模型
logits, values = model(prompt)                 # 前向计算得到策略输出logits和状态价值估计
response = sample_from_logits(logits)          # 按策略采样生成完整回答
with torch.no_grad():
    reward = reward_model(prompt, response)    # 计算最终奖励R(prompt, response)
    # 计算每个token的即时奖励，这里只有最后一个token有奖励R，其余为0
    rewards = torch.zeros(response_length); rewards[-1] = reward  
    old_log_probs = compute_log_probs(logits, response)   # 记录旧策略下各token对数概率
# 计算优势（这里用简单法：回报 - 价值预测）
returns = compute_returns(rewards, gamma=1.0)  
advantages = returns - values.detach()         # 用模型预测的值作为baseline
# 再次计算策略在新参数下的log概率（PPO通常会跑多个epoch，这里假定一次）
new_logits, new_values = model(prompt) 
new_log_probs = compute_log_probs(new_logits, response)
# PPO策略损失：剪辑比例 r 和 优势
log_ratio = new_log_probs - old_log_probs
ratio = log_ratio.exp()
pg_loss = -torch.mean(torch.min(ratio * advantages, torch.clamp(ratio, 1-eps, 1+eps) * advantages))
vf_loss = F.mse_loss(new_values, returns)      # 值函数损失
entropy = -torch.mean(torch.sum(F.softmax(new_logits, dim=-1) * F.log_softmax(new_logits, dim=-1), dim=-1))
loss = pg_loss + c1 * vf_loss - c2 * entropy   # 总损失
optimizer.zero_grad()
loss.backward()
optimizer.step()
