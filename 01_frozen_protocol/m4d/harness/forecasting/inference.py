import torch
def forecast(model,history):
    model.eval()
    with torch.no_grad(): return model(torch.as_tensor(history,dtype=torch.float32))
