
def linear_search(arr, target):
    for i in range(len(arr)):
        if arr[i] == target:
            return i

    return -1


def binary_search(arr, target):
    arr.sort()

    low = 0
    high = len(arr) - 1

    while low <= high:
        mid = (low + high) // 2

        if arr[mid] == target:
            return mid

        elif arr[mid] < target:
            low = mid + 1

        else:
            high = mid - 1

    return -1


def hash_search(arr, target):
    size = len(arr) * 2 + 1
    hash_table = [None] * size

    for value in arr:
        index = value % size

        while hash_table[index] is not None:
            index = (index + 1) % size

        hash_table[index] = value

    index = target % size
    start = index

    while hash_table[index] is not None:
        if hash_table[index] == target:
            return index

        index = (index + 1) % size

        if index == start:
            break

    return -1


def main():
    arr = list(map(int, input("Enter numbers separated by spaces: ").split()))

    print("\nChoose a search method:")
    print("1. Linear Search")
    print("2. Binary Search")
    print("3. Hash Search")

    choice = int(input("Enter your choice (1-3): "))
    target = int(input("Enter the number to search: "))

    if choice == 1:
        result = linear_search(arr, target)

    elif choice == 2:
        result = binary_search(arr, target)

    elif choice == 3:
        result = hash_search(arr, target)

    else:
        print("Invalid choice!")
        return

    if result != -1:
        print(f"Element {target} found at index {result} ")
    else:
        print("Element not found.")


main()



