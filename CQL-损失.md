[离线RL场景中为什么需要CQL](https://docs.qq.com/aio/DV0hnSU9EUGFWd3dR)

计算过程

cql_loss = q_out.logsumexp(-1).mean() - q.mean()

```python

假设 batch_size=3，简化动作空间为 6 个（实际是 47 个）。                                                              
                                                                                                                        
  原始数据                                                                                                              
   
  masks:       # True=合法                                                                                              
    样本0: [F, F, T, F, T, F]   合法动作: 2, 4                                                                          
    样本1: [F, T, F, T, F, T]   合法动作: 1, 3, 5                                                                       
    样本2: [T, T, T, T, F, F]   合法动作: 0, 1, 2, 3                                                                    
                                                                                                                        
  actions:     # 实际采取的动作                                                                                         
    样本0: 2                                                                                                            
    样本1: 1                                                                                                            
    样本2: 0                                                                                                            
                                                                                                                        
  网络输出 q_out                                                                                                        
                                                                                                                        
  非法动作被 mask 为 -inf：                                                                                             
                  
  q_out:                                                                                                                
    样本0: [-inf, -inf,  1.5, -inf,  0.3, -inf]                                                                         
    样本1: [-inf,  2.0, -inf, -0.5, -inf,  1.2]                                                                         
    样本2: [ 0.8,  1.3, -0.2,  0.5, -inf, -inf]                                                                         
                                                                                                                        
  取实际动作的 Q 值                                                                                                     
                                                                                                                        
  q = q_out[range(3), actions]                                                                                          
    = [q_out[0,2], q_out[1,1], q_out[2,0]]                                                                              
    = [1.5,  2.0,  0.8]                                                                                                 
                                                                                                                        
  算 logsumexp(-1)                                                                                                      
                                                                                                                        
  对每行算 log(Σ exp(Q))，-inf 的项 exp 后为 0 不参与：                                                                 
                  
  样本0: log(exp(1.5) + exp(0.3))                                                                                       
        = log(4.482 + 1.350)                                                                                            
        = log(5.832) = 1.763                                                                                            
                                                                                                                        
  样本1: log(exp(2.0) + exp(-0.5) + exp(1.2))                                                                           
        = log(7.389 + 0.607 + 3.320)                                                                                    
        = log(11.316) = 2.427                                                                                           
                                                                                                                        
  样本2: log(exp(0.8) + exp(1.3) + exp(-0.2) + exp(0.5))                                                                
        = log(2.226 + 3.669 + 0.819 + 1.649)                                                                            
        = log(8.363) = 2.124                                                                                            
                                                                                                                        
  q_out.logsumexp(-1) = [1.763, 2.427, 2.124]                                                                           
  q_out.logsumexp(-1).mean() = (1.763 + 2.427 + 2.124) / 3 = 2.105                                                      
                                                                                                                        
  算 q.mean()                                                                                                           
                                                                                                                        
  q.mean() = (1.5 + 2.0 + 0.8) / 3 = 1.433                                                                              
                                                                                                                        
  最终 CQL loss                                                                                                         
                                                                                                                        
  cql_loss = 2.105 - 1.433 = 0.672                                                                                      
                                                                                                                        
  直觉理解                                                                                                              
                                                                                                                        
  logsumexp ≈ 平滑的最大值，接近"所有合法动作中最高的 Q 值"。CQL loss ≈ max(所有动作Q) - mean(采取动作Q)：              
                  
  - 如果存在未采取动作的 Q 值比采取动作还高 → logsumexp 大，cql_loss 大 → 梯度压低那些未采取的高 Q 值                   
  - 如果采取动作的 Q 值已经是最高的 → logsumexp ≈ q.mean() → cql_loss ≈ 0 → 不需要额外修正
```

# logsumexp 为什么 ≈ 平滑的最大值

  log就是ln

  logsumexp(x) = log(Σ exp(x_i))                                                                                        
               = log(exp(max) * (1 + Σ exp(x_i - max)))                                                                 
               = max + log(1 + Σ exp(x_i - max))                                                                        
                                                                                                                        
  后面那项 log(1 + ...) 一定 ≥ 0，所以：                                                                                
                                                                                                                        
  max(x) ≤ logsumexp(x) ≤ max(x) + log(n)                                                                               
                                                                                                                        
  n 是元素个数。                                                                                                        
                                                                                                                        
  两种极端情况                                                                                                          
                  
  最大值远大于其他值：

  x = [10, 1, -3]                                                                                                       
  logsumexp = log(exp(10) + exp(1) + exp(-3))                                                                           
           ≈ log(22026 + 2.7 + 0.05)                                                                                    
           ≈ log(22029) ≈ 10.0001                                                                                       
  max = 10                                                                                                              
                                                                                                                        
  几乎就是 max。                                                                                                        
                  
  所有值相等：                                                                                                          
                  
  x = [2, 2, 2]                                                                                                         
  logsumexp = log(3 * exp(2)) = 2 + log(3) ≈ 3.099                                                                      
  max = 2                                                                                                               
                                                                                                                        
  比 max 大 log(3)。                                                                                                    
                  
  所以                                                                                                                  
                  
  logsumexp 永远 ≥ max，但大不了太多（最多 log(n)）。它像 max 一样被最大值主导，但可微，梯度能回传。实际就是 max        
  的可微替代。 