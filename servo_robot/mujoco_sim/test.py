import jax.numpy as jp

def test():
    all_idx = [3,4,0,9]
    all_idx = jp.array(all_idx).sort()
    print(all_idx)

if __name__ == "__main__":
    test()
