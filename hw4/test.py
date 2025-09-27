class Print:
    def __init__(self, print_val=0):
        self.print_val = print_val
    
    def print(self):
        print(self.print_val)


a = Print(5)
a.print()

a.print_val = 6
a.print()