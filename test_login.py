import earthaccess

auth = earthaccess.login()
print("Logged in:", auth.authenticated)