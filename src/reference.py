"""Reference scheduling algorithm; not a GPU implementation."""
class Scheduler:
    def __init__(self, profiles=3, fps=60, beta=.2, stable=30):
        self.profile=0
        self.profiles=profiles
        self.budget=1000/fps
        self.beta=beta
        self.stable=stable
        self.mean=None
        self.count=0
    def update(self, ms, dropped=False):
        self.mean=ms if self.mean is None else (1-self.beta)*self.mean+self.beta*ms
        if dropped or self.mean>.85*self.budget:
            self.profile=max(0,self.profile-1)
            self.count=0
        elif self.mean<.55*self.budget:
            self.count+=1
            if self.count>=self.stable:
                self.profile=min(self.profiles-1,self.profile+1)
                self.count=0
        else:
            self.count=0
        return self.profile

def expand_luminance(L, H=4, gamma=2):
    if not 0<=L<=1 or H<1 or gamma<=1:
        raise ValueError("invalid luminance parameters")
    return L+(H-1)*L**gamma

