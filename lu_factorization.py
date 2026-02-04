
import numpy as np
def lu_factorization(A,b):
    n = A.shape[0]
    L = np.zeros((n,n))
    U = np.zeros((n,n))
    for i in range(n):
        L[i,i] = 1
        for j in range(i,n):
            U[i,j] = A[i,j] - np.dot(L[i,:i],U[:i,j])
            if i < j:
                L[j,i] = (A[j,i] - np.dot(L[j,:i],U[:i,i]))/U[i,i]

    y = np.linalg.solve(L,b)
    x = np.linalg.solve(U,y)
    return L, U, x

if __name__ == "__main__":
    try:
        n = int(input("n = ").strip()) # Read n
        print(f"Enter {n} rows, each with {n+1} numbers (last number is RHS)")
        
        # Read the augmented matrix and split into A and b
        augmented_matrix_rows = []
        for i in range(n):
            while True:
                parts = input(f"Row {i+1}: ").strip().split()
                if len(parts) != n + 1:
                    print("Wrong count. Try again.")
                    continue
                try:
                    augmented_matrix_rows.append([float(x) for x in parts])
                    break
                except ValueError:
                    print("Bad numbers. Try again.")
        
        augmented_matrix = np.array(augmented_matrix_rows, dtype=float)
        A = augmented_matrix[:, :-1]  # All columns except the last one
        b = augmented_matrix[:, -1]   # Only the last column

        L, U, x = lu_factorization(A, b) # Solve system
        print("L =")
        print(L)
        print("U =")
        print(U)
        print("Solution:", x) # Print solution

    except ValueError as e:
        print(f"Error: {e}")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")

