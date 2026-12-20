"""
gen_data.py - builds a *representative sample bucket* of REAL FILES (PDF w/ text layer, scanned PDF,
JPG/PNG/TIFF scans with blur/skew/noise/JPEG artefacts, DOCX, XLSX, EML, TXT) for the 15 classes,
plus a manifest.csv (name, size, format, sha256, label) like the free S3 inventory.

Public Indian bank-document datasets do not exist (PII), so documents are synthesized from
realistic templates: issuer/variant diversity, weak-title and continuation pages, cross-class
vocabulary bleed (e.g. loan forms listing 'salary slips' as enclosures), and degraded scans.
"""
import random, os, io, csv, hashlib, shutil, email.message, json
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

CLASSES = ["Bank Statement","Legal Contract","Proof of Identity","Proof of Address","Loan Application",
 "Salary Slip","ITR","Property & Collateral","Credit Card Application","Credit Card Statement",
 "Class 10 Marksheet","Class 12 Marksheet","Company Constitution & BR","GST Registration/Return",
 "Audited Financial Statements"]
CRITICAL = {"Legal Contract","Proof of Identity","Proof of Address","Property & Collateral","Company Constitution & BR"}
C = {c:i for i,c in enumerate(CLASSES)}
# realistic bucket prior (statements, IDs, salary slips dominate; constitution/audited FS are rare)
PRIOR = np.array([.14,.04,.13,.09,.08,.12,.05,.04,.05,.08,.04,.04,.02,.04,.04]); PRIOR/=PRIOR.sum()

FN="Aarav Priya Rohan Sneha Vikram Anjali Rahul Neha Amit Kavya Suresh Meera Karan Divya Arjun Pooja Nikhil Ishita Manish Ritu".split()
LN="Sharma Verma Iyer Reddy Patel Singh Gupta Nair Mehta Khan Joshi Das Rao Bansal Kulkarni Chopra Malhotra Menon".split()
CITY="Mumbai Delhi Bengaluru Pune Chennai Hyderabad Kolkata Jaipur Lucknow Ahmedabad Indore Nagpur".split()
STATE="Maharashtra Karnataka Tamil_Nadu Delhi Gujarat Rajasthan Telangana Uttar_Pradesh West_Bengal".split()
BANK=["HDFC Bank","ICICI Bank","State Bank of India","Axis Bank","Kotak Mahindra Bank","Punjab National Bank","Bank of Baroda","IDFC FIRST Bank"]
COMP=["Sunrise","Apex","Bluewave","Metro","Orion","Zenith","Nova","Prime","Vertex","Lotus","Heritage","Quantum"]
CSUF=["Technologies Private Limited","Industries Limited","Traders Private Limited","Logistics Private Limited","Foods Limited","Infra Private Limited"]
BOARD=["Central Board of Secondary Education","Maharashtra State Board","Council for the Indian School Certificate Examinations","Karnataka Secondary Education Board","Tamil Nadu State Board"]

R = random.Random(11)
def name(): return f"{R.choice(FN)} {R.choice(LN)}"
def comp(): return f"{R.choice(COMP)} {R.choice(CSUF)}"
def date(y0=2018,y1=2025): return f"{R.randint(1,28):02d}/{R.randint(1,12):02d}/{R.randint(y0,y1)}"
def amt(lo=500,hi=900000): return f"{R.randint(lo,hi):,}"
def pan(): return "".join(R.choices("ABCDEFGHJK",k=5))+str(R.randint(1000,9999))+R.choice("ABCDEFGH")
def digits(n): return "".join(R.choices("0123456789",k=n))
def gstin(): return f"{R.randint(10,35)}{pan()}{R.randint(1,9)}Z{R.randint(1,9)}"
def ifsc(): return R.choice(["HDFC","ICIC","SBIN","UTIB","KKBK"])+"0"+digits(6)
def addr(): return f"{R.randint(1,400)}, {R.choice(['MG Road','Park Street','Station Road','Gandhi Nagar','Lake View Colony'])}, {R.choice(CITY)}, {R.choice(STATE).replace('_',' ')} - {R.randint(110001,600099)}"
def emp(): return f"{R.choice(FN)} {R.choice(LN)}"

# block kinds: T title, H header/identity info, t text, r table row
def T(x): return ("T",x)
def H(x): return ("H",x)
def t(x): return ("t",x)
def r(*cells): return ("r",list(cells))

def g_bank():
    b=R.choice(BANK); n=name()
    bl=[T(b),T(R.choice(["STATEMENT OF ACCOUNT","Account Statement","Statement of Account for the period"])),
        H(f"Account Holder: {n}"),H(f"Account Number: {digits(12)}   IFSC: {ifsc()}"),H(f"Statement Period: {date()} to {date()}"),
        t(f"Opening Balance: {amt()}"),r("Txn Date","Narration","Chq/Ref No","Withdrawal","Deposit","Balance")]
    for _ in range(R.randint(7,10)):
        bl.append(r(date(),R.choice(["UPI/"+digits(8),"NEFT-"+comp()[:10],"ATM WDL","IMPS/"+digits(6),"POS "+R.choice(CITY)]),digits(6),amt(100,50000) if R.random()<.5 else "-",amt(100,80000) if R.random()<.5 else "-",amt()))
    bl.append(t(f"Closing Balance: {amt()}")); return bl
def g_ccs():
    b=R.choice(BANK)
    bl=[T(b+" "+R.choice(["Credit Card Statement","Card Statement","Credit Card Monthly Statement"])),H(f"Card No: XXXX XXXX XXXX {digits(4)}"),H(f"Name: {name()}"),
        t(f"Statement Date: {date()}   Payment Due Date: {date()}"),t(f"Total Amount Due: {amt(1000,150000)}   Minimum Amount Due: {amt(200,9000)}"),
        t(f"Credit Limit: {amt(50000,500000)}   Available Credit Limit: {amt(1000,300000)}   Reward Points: {digits(4)}"),r("Date","Merchant","Amount (Dr/Cr)")]
    for _ in range(R.randint(6,9)): bl.append(r(date(),R.choice(["AMAZON","SWIGGY","UBER INDIA","BIGBAZAAR","IRCTC","EMI "+R.choice(BANK)]),amt(100,30000)))
    if R.random()<.4: bl.append(t("Previous Balance: "+amt()+"  Finance Charges: "+amt(0,3000)))
    return bl
def g_id():
    k=R.choice(["pan","passport","dl","aadhaar"])
    if k=="pan": return [T("INCOME TAX DEPARTMENT"),T("GOVT. OF INDIA"),t("Permanent Account Number"),H(pan()),H(f"Name: {name()}"),H(f"Father's Name: {name()}"),H(f"Date of Birth: {date(1960,2002)}"),t("Signature")]
    if k=="passport": return [T("REPUBLIC OF INDIA"),T("PASSPORT"),H("Type P   Country Code IND"),H(f"Passport No: {R.choice('KLMNPZ')}{digits(7)}"),H(f"Surname: {R.choice(LN)}"),H(f"Given Names: {R.choice(FN)}"),t("Nationality: INDIAN"),t(f"Date of Birth: {date(1960,2002)}  Place of Birth: {R.choice(CITY)}"),t(f"Date of Issue: {date(2015,2024)}  Date of Expiry: {date(2026,2034)}")]
    if k=="dl": return [T("DRIVING LICENCE"),T(f"Union of India - {R.choice(STATE).replace('_',' ')}"),H(f"DL No: MH{digits(2)} {digits(11)}"),H(f"Name: {name()}"),t(f"S/W/D of: {name()}"),t(f"Date of Birth: {date(1960,2002)}  Blood Group: {R.choice(['A+','B+','O+','AB+'])}"),t(f"Valid Till: {date(2026,2040)}  Class of Vehicle: LMV MCWG")]
    return [T("Government of India"),T("Unique Identification Authority of India"),H(f"Name: {name()}"),t(f"DOB: {date(1960,2002)}"),t(R.choice(["Male","Female"])),H(f"Aadhaar No: {digits(4)} {digits(4)} {digits(4)}"),t("Aadhaar - Aam Aadmi ka Adhikaar")]
def g_addr():
    k=R.choice(["aadhaar","voter","passport","dl"])
    if k=="aadhaar": return [T("Unique Identification Authority of India"),H(f"Address: S/O {name()}, {addr()}"),H(f"Aadhaar No: {digits(4)} {digits(4)} {digits(4)}"),t("Aadhaar is proof of identity, not of citizenship"),t("Address as per record")]
    if k=="voter": return [T("ELECTION COMMISSION OF INDIA"),T("Elector's Photo Identity Card"),H(f"EPIC No: {''.join(R.choices('ABCDEFGH',k=3))}{digits(7)}"),H(f"Elector's Name: {name()}"),t(f"Father's Name: {name()}"),H(f"Address: {addr()}"),t(f"Assembly Constituency: {R.choice(CITY)}")]
    if k=="passport": return [T("REPUBLIC OF INDIA PASSPORT"),t(f"Name of Father: {name()}"),t(f"Name of Mother: {name()}"),t(f"Name of Spouse: {name()}"),H(f"Address: {addr()}"),t(f"Old Passport No: {R.choice('KLMNPZ')}{digits(7)}"),t(f"File No: DL{digits(11)}")]
    return [T("DRIVING LICENCE - ADDRESS"),H(f"Permanent Address: {addr()}"),H(f"Temporary Address: {addr()}"),t(f"DL No: MH{digits(2)} {digits(11)}"),t("Issued at "+R.choice(CITY))]
def g_loan():
    bl=[T(R.choice(["LOAN APPLICATION FORM","Application for Personal Loan","Home Loan Application Form"])),H(f"Applicant Name: {name()}   DOB: {date(1960,2000)}"),H(f"PAN: {pan()}   Aadhaar: {digits(12)}"),
        t(f"Amount of Loan Required: {amt(100000,5000000)}   Tenure Requested: {R.choice([12,24,36,60,120])} months"),t(f"Purpose of Loan: {R.choice(['Home purchase','Education','Business expansion','Medical','Renovation'])}"),
        t(f"Employment Details: {comp()}   Monthly Income: {amt(25000,300000)}"),t(f"Existing Liabilities (EMIs): {amt(0,40000)}"),t("Co-applicant / Guarantor details: ________")]
    if R.random()<.6: bl.append(t("Enclosures: PAN copy, last 3 salary slips, 6 months bank statement, ITR"))
    bl+= [t("Declaration: I declare the information is true"),t("Signature of Applicant")]; return bl
def g_ccapp():
    bl=[T(R.choice(["CREDIT CARD APPLICATION FORM","Apply for Credit Card","Credit Card Application"])),t(f"Card Variant: {R.choice(['Platinum','Gold','Rewards','Travel'])}   Credit Limit Requested: {amt(50000,500000)}"),
        H(f"Applicant Name: {name()}   Date of Birth: {date(1960,2000)}"),H(f"PAN: {pan()}"),t(f"Mother's Maiden Name: {R.choice(LN)}"),t(f"Residence Type: {R.choice(['Owned','Rented','Company leased'])}"),
        t(f"Employer: {comp()}   Annual Income: {amt(300000,3000000)}"),t(f"Office Address: {addr()}"),t("Add-on card required: Yes / No")]
    if R.random()<.4: bl.append(t("Documents: ID proof, address proof, income proof"))
    bl+= [t("Declaration"),t("Signature")]; return bl
def g_salary():
    b=int(R.randint(25000,180000)); hra=b//3; sp=b//5
    bl=[T(comp()),T(R.choice(["PAYSLIP for the month of ","Salary Slip - ","Pay Slip "])+R.choice(["March 2024","July 2024","Nov 2023","Jan 2025"])),H(f"Employee ID: {digits(5)}   Name: {emp()}"),H(f"Designation: {R.choice(['Manager','Analyst','Engineer','Executive'])}   PAN: {pan()}   UAN: {digits(12)}"),
        r("Earnings","Amount","Deductions","Amount"),r("Basic",f"{b:,}","Provident Fund",f"{b//8:,}"),r("HRA",f"{hra:,}","Professional Tax","200"),r("Special Allowance",f"{sp:,}","TDS",f"{b//12:,}"),
        t(f"Gross Salary: {b+hra+sp:,}   Net Pay: {int((b+hra+sp)*.82):,}")]
    return bl
def g_itr():
    bl=[T(R.choice(["INDIAN INCOME TAX RETURN ITR-1 (SAHAJ)","ITR-V Acknowledgement","Income Tax Return - ITR-2"])),H(f"Assessment Year: 20{R.randint(20,25)}-{R.randint(21,26)}"),H(f"PAN: {pan()}   Name: {name()}"),
        t(f"Gross Total Income: {amt(300000,3000000)}   Deductions under Chapter VI-A (80C): {amt(10000,150000)}"),t(f"Total Income: {amt(200000,2900000)}   Total Tax Payable: {amt(0,500000)}   Refund: {amt(0,80000)}"),
        t(f"Acknowledgement Number: {digits(15)}   e-Filed on {date(2019,2025)}"),t("Verification: e-Verified using Aadhaar OTP")]
    if R.random()<.35: bl.append(t("Details of salary income as per Form 16 from employer"))
    return bl
def g_prop():
    k=R.choice(["deed","valuation","title"])
    if k=="deed": return [T("SALE DEED"),t(f"This Sale Deed is executed on {date()} at {R.choice(CITY)} between {name()} (Vendor) and {name()} (Vendee)"),t(f"Property bearing Survey No {R.randint(1,900)} admeasuring {R.randint(600,4000)} sq ft"),t(f"Boundaries: North {R.choice(['Road','Plot 12','Nala'])}, South Plot {R.randint(1,50)}"),t(f"Sale consideration {amt(1000000,50000000)} paid; registered before Sub-Registrar {R.choice(CITY)}")]
    if k=="valuation": return [T("PROPERTY VALUATION REPORT"),H(f"Valuer: {name()}, Approved Valuer"),t(f"Property: {addr()}"),t(f"Plot Area {R.randint(600,4000)} sq ft; Built-up Area {R.randint(500,3000)} sq ft"),t(f"Market Value: {amt(1000000,50000000)}   Distress Value: {amt(800000,40000000)}"),t("Purpose: Mortgage / collateral for loan")]
    return [T("TITLE DEED / ENCUMBRANCE CERTIFICATE"),t(f"Khata No {R.randint(1,9000)} Survey No {R.randint(1,900)}"),t(f"Certified that the property of {name()} is free from encumbrance for the period {date()} to {date()}"),t(f"Sub-Registrar Office {R.choice(CITY)}")]
def g_legal():
    k=R.choice(["service","loan","lease","nda"])
    nm={"service":"SERVICE AGREEMENT","loan":"LOAN AGREEMENT","lease":"LEASE AGREEMENT","nda":"NON-DISCLOSURE AGREEMENT"}[k]
    bl=[T(R.choice([nm,"AGREEMENT",nm.title()])),t(f"This Agreement is made on {date()} between {comp()} (hereinafter 'the First Party') and {comp()} (hereinafter 'the Second Party')."),t("WHEREAS the parties wish to record the terms of their arrangement:")]
    for i in range(R.randint(3,5)): bl.append(t(f"{i+1}. "+R.choice(["Term and Termination: this agreement shall remain in force for 24 months.","The Second Party shall indemnify the First Party against all liability.","Governing Law and Jurisdiction: courts at "+R.choice(CITY)+" shall have jurisdiction.","Force majeure: neither party is liable for delays beyond reasonable control.","Disputes shall be referred to arbitration."])))
    if k=="lease": bl.append(t(f"Premises: {addr()} admeasuring {R.randint(400,2500)} sq ft"))
    if k=="loan" and R.random()<.5: bl.append(t("The loan is secured by mortgage of the property described in the Schedule"))
    bl.append(t("IN WITNESS WHEREOF the parties have signed")); return bl
def g_marks(cls12):
    b=R.choice(BOARD); strong=R.random()<.78
    if cls12: title=R.choice(["SENIOR SCHOOL CERTIFICATE EXAMINATION (CLASS XII)","Higher Secondary Certificate Examination","Statement of Marks - Class 12"]); subj=R.sample(["English","Physics","Chemistry","Mathematics","Biology","Accountancy","Economics","Computer Science"],5)
    else: title=R.choice(["SECONDARY SCHOOL EXAMINATION (CLASS X)","Secondary School Certificate (SSC)","Statement of Marks - Class 10"]); subj=R.sample(["English","Hindi","Mathematics","Science","Social Science","Sanskrit","Information Technology"],5)
    bl=[T(b)]+([T(title)] if strong else [T("STATEMENT OF MARKS")])+[H(f"Roll No: {digits(7)}   Name: {name()}"),H(f"Mother's Name: {name()}   Father's Name: {name()}"),t(f"School: {R.choice(CITY)} Public School"),r("Subject","Theory","Practical","Total")]
    for s in subj: bl.append(r(s,R.randint(55,98),R.randint(15,30),R.randint(70,125)))
    bl.append(t("Result: PASS   Qualified for higher studies")); return bl
def g_company():
    k=R.choice(["moa","aoa","coi","br"]); c=comp()
    if k=="moa": return [T("MEMORANDUM OF ASSOCIATION"),T(f"OF {c.upper()}"),t(f"I. The name of the Company is {c}"),t(f"II. The registered office will be situated in {R.choice(STATE).replace('_',' ')}"),t("III. The objects for which the Company is established are:"),t(f"V. The authorised share capital is Rs {amt(100000,10000000)}")]
    if k=="aoa": return [T("ARTICLES OF ASSOCIATION"),T(f"OF {c.upper()}"),t("1. The regulations in Table F shall apply to the Company"),t("2. Share capital and variation of rights; directors; general meetings; borrowing powers")]
    if k=="coi": return [T("CERTIFICATE OF INCORPORATION"),t(f"I hereby certify that {c} is this day incorporated under the Companies Act, 2013"),H(f"CIN: U{digits(5)}MH{R.randint(2005,2023)}PTC{digits(6)}"),t(f"Given at {R.choice(CITY)}, Registrar of Companies")]
    return [T(c),T("CERTIFIED TRUE COPY OF THE RESOLUTION PASSED AT THE MEETING OF THE BOARD OF DIRECTORS"),t(f"held on {date()} at the registered office"),t(f"RESOLVED THAT {name()}, Director, be and is hereby authorised to avail a loan facility from {R.choice(BANK)}"),t("RESOLVED FURTHER THAT the common seal be affixed")]
def g_gst():
    if R.random()<.5: return [T("FORM GST REG-06"),T("Registration Certificate"),H(f"GSTIN: {gstin()}"),H(f"Legal Name: {name()}   Trade Name: {comp()}"),t(f"Constitution of Business: {R.choice(['Proprietorship','Private Limited Company','Partnership'])}"),t(f"Date of liability: {date()}   Type of Registration: Regular")]
    return [T("FORM GSTR-3B"),H(f"GSTIN: {gstin()}   Legal Name: {comp()}"),t(f"Tax period: {R.choice(['April','July','October','January'])}   Year: 20{R.randint(20,25)}"),r("Nature of supplies","Taxable value","IGST","CGST","SGST"),r("Outward taxable supplies",amt(),amt(0,90000),amt(0,90000),amt(0,90000)),r("Eligible ITC","-",amt(0,90000),amt(0,90000),amt(0,90000))]
def g_fs():
    c=comp(); y=R.randint(2021,2025)
    if R.random()<.55:
        bl=[T(c),T(f"BALANCE SHEET AS AT 31ST MARCH {y}"),r("Particulars","Note","Current Year","Previous Year"),r("Equity Share Capital",2,amt(),amt()),r("Reserves and Surplus",3,amt(),amt()),r("Long-term Borrowings",4,amt(),amt()),r("Current Liabilities",5,amt(),amt()),r("Total Assets","",amt(),amt())]
    else:
        bl=[T(c),T(f"STATEMENT OF PROFIT AND LOSS FOR THE YEAR ENDED 31ST MARCH {y}"),r("Particulars","Note","Current Year","Previous Year"),r("Revenue from Operations",12,amt(),amt()),r("Depreciation",13,amt(),amt()),r("Profit before tax","",amt(),amt())]
    if R.random()<.7: bl.append(t(f"As per our report of even date, for {R.choice(LN)} & Associates, Chartered Accountants, Firm Regn No {digits(6)}W. Independent Auditor's Report attached"))
    return bl
GEN={"Bank Statement":g_bank,"Legal Contract":g_legal,"Proof of Identity":g_id,"Proof of Address":g_addr,"Loan Application":g_loan,"Salary Slip":g_salary,"ITR":g_itr,
 "Property & Collateral":g_prop,"Credit Card Application":g_ccapp,"Credit Card Statement":g_ccs,"Class 10 Marksheet":lambda:g_marks(False),"Class 12 Marksheet":lambda:g_marks(True),
 "Company Constitution & BR":g_company,"GST Registration/Return":g_gst,"Audited Financial Statements":g_fs}
LONG={"Bank Statement","Credit Card Statement","Legal Contract","Property & Collateral","Audited Financial Statements","ITR","Company Constitution & BR"}

SYN=[("Opening Balance","Brought Forward"),("Closing Balance","Carried Forward"),("STATEMENT OF ACCOUNT","ACCOUNT SUMMARY"),("Statement of Account","Account Summary"),("Account Statement","Account Summary"),
 ("Credit Card Statement","Card Summary"),("Card Statement","Card Summary"),("Total Amount Due","Amount Payable"),("Minimum Amount Due","Min Payment Due"),
 ("PAYSLIP","REMUNERATION ADVICE"),("Pay Slip","Pay Advice"),("Salary Slip","Pay Advice"),("Net Pay","Take Home"),("Gross Salary","Gross Pay"),
 ("INDIAN INCOME TAX RETURN","RETURN OF INCOME"),("Income Tax Return","Return of Income"),("ITR-V Acknowledgement","Acknowledgement of Return"),
 ("LOAN APPLICATION FORM","REQUEST FOR FINANCE"),("Application for Personal Loan","Finance Request Form"),("Home Loan Application Form","Home Finance Request"),
 ("CREDIT CARD APPLICATION FORM","CARD REQUEST FORM"),("Credit Card Application","Card Request"),("Apply for Credit Card","Card Enrolment"),
 ("SALE DEED","DEED OF CONVEYANCE"),("PROPERTY VALUATION REPORT","REAL ESTATE ASSESSMENT"),("TITLE DEED","OWNERSHIP RECORD"),
 ("AGREEMENT","CONTRACT"),("Agreement","Contract"),("SECONDARY SCHOOL EXAMINATION","SECONDARY EXAM RESULT"),("SENIOR SCHOOL CERTIFICATE EXAMINATION","SENIOR EXAM RESULT"),
 ("MEMORANDUM OF ASSOCIATION","CONSTITUTIONAL DOCUMENT (MOA)"),("BALANCE SHEET","STATEMENT OF FINANCIAL POSITION"),("Registration Certificate","Certificate of Enrolment"),
 ("Date of Birth","D.O.B."),("Permanent Account Number","PAN Card Number"),("Aadhaar","UID"),("Name:","Full Name:"),("Address:","Residing at:")]
def _syn(v):
    for a,b in SYN_PICK:
        if isinstance(v,list): v=[(c.replace(a,b) if isinstance(c,str) else c) for c in v]
        else: v=v.replace(a,b)
    return v
SYN_PICK=[]
BOILER=["This is a computer generated document and does not require a signature.","For any queries please contact our customer care on 1800 000 0000 or visit your nearest branch.",
 "Please examine the entries and report any discrepancy within 15 days of receipt, failing which this will be deemed correct.","The information contained herein is confidential and meant for the addressee only.",
 "Registered Office: Corporate Centre, Bandra Kurla Complex, Mumbai 400051. CIN L00000MH1994PLC000000.","Terms and conditions apply. Kindly refer to our website for the latest schedule of charges.",
 "Page intentionally left blank for stamping.","Scanned copy - original to be verified at the time of disbursal.","Please do not share your OTP, PIN or password with anyone.","Issued subject to the provisions of applicable law and regulations."]
LAST_ALT=-1
def make_blocks(cls, shift=False):
    """returns (blocks, amb). shift=True simulates issuer templates / wording NEVER seen in training.
    amb=True means page 1 genuinely lacks the cues (continuation page, or no title + foreign text)."""
    global SYN_PICK, LAST_ALT
    LAST_ALT=-1; bl=GEN[cls](); amb=False; bleed=False
    if cls in ("Proof of Identity","Proof of Address") and R.random()<.12:      # both sides of a card on one scan
        other="Proof of Address" if cls=="Proof of Identity" else "Proof of Identity"; bl=bl+GEN[other](); LAST_ALT=C[other]
    if R.random()<.8:
        for ln in R.sample(BOILER,R.randint(2,5)): bl.insert(R.choice([len(bl),len(bl),R.randint(1,len(bl))]),t(ln))
    if R.random()<.25:                    # foreign lines (cover notes, enclosures, stamps) from another class
        other=R.choice([c for c in CLASSES if c!=cls]); extra=[b for b in GEN[other]() if b[0] in("t","H")]
        for b in R.sample(extra,min(len(extra),R.randint(1,3))): bl.insert(R.randint(1,len(bl)),b)
        bleed=True
    if shift:
        SYN_PICK=[p for p in SYN if R.random()<.55]; bl=[(k,_syn(v)) for k,v in bl]
    x=R.random()
    if cls in LONG and x<.08:             # page-2-of-N continuation: no title, no header
        bl=[b for b in bl if b[0] in ("r","t")][2:] or bl[-3:]; bl.append(t(f"Page {R.randint(2,6)} of {R.randint(6,9)}")); amb=True
    elif x<.34:                           # title missing / cropped (logo-only header)
        bl=[b for b in bl if b[0]!="T"]; amb = bleed and shift
    return bl, amb

def blocks_text(bl):
    out=[]
    for k,v in bl: out.append(" | ".join(map(str,v)) if k=="r" else v)
    return "\n".join(out)

# ---- format mix conditioned on class (approximates manifest: pdf45 jpg18 tiff10 docx8 png6 eml5 xlsx4 txt2) ----
FMT=["pdf_text","pdf_scan","jpg","png","tiff","docx","xlsx","eml","txt"]
FW={"Bank Statement":[.40,.10,.04,.02,.04,.04,.20,.12,.04],"Legal Contract":[.40,.15,.0,.0,.10,.30,0,.05,0],"Proof of Identity":[.10,.10,.40,.18,.18,0,0,.02,.02],
 "Proof of Address":[.10,.10,.40,.18,.18,0,0,.02,.02],"Loan Application":[.40,.20,.05,.05,.05,.12,0,.10,.03],"Salary Slip":[.45,.10,.05,.03,.03,.05,.15,.12,.02],
 "ITR":[.60,.10,.04,.02,.04,0,.05,.15,0],"Property & Collateral":[.35,.30,.05,.02,.25,.03,0,0,0],"Credit Card Application":[.40,.20,.08,.06,.08,.08,0,.08,.02],
 "Credit Card Statement":[.60,.08,.02,.02,.03,0,.05,.18,.02],"Class 10 Marksheet":[.25,.20,.20,.10,.20,0,0,.05,0],"Class 12 Marksheet":[.25,.20,.20,.10,.20,0,0,.05,0],
 "Company Constitution & BR":[.45,.25,0,0,.12,.15,0,.03,0],"GST Registration/Return":[.60,.08,.02,.02,.03,0,.18,.05,.02],"Audited Financial Statements":[.60,.12,0,0,.08,.03,.15,.0,.02]}
def pick_fmt(cls):
    w=np.array(FW[cls],float); return FMT[int(np.random.default_rng(R.randint(0,10**9)).choice(len(FMT),p=w/w.sum()))]

# ---- image rendering ----
F=lambda s,b=False,serif=False: ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/DejaVu{'Serif' if serif else 'Sans'}{'-Bold' if b else ''}.ttf",s)
W,Hh=1240,1754
SIGS={"Bank Statement":"bar_left","Credit Card Statement":"box_tr","Proof of Identity":"photo_card","Proof of Address":"card_text","Loan Application":"checkgrid","Credit Card Application":"checkgrid_s",
 "Salary Slip":"band2","ITR":"stamp","Property & Collateral":"dborder","Legal Contract":"plain","Company Constitution & BR":"emblem_c","Class 10 Marksheet":"frame","Class 12 Marksheet":"frame",
 "GST Registration/Return":"emblem_tl","Audited Financial Statements":"sigline"}
def draw_sig(d,sig):
    _o=R.randint(-12,12); j=lambda a:a+_o
    if sig=="bar_left": d.rectangle([j(40),j(150),j(70),j(1500)],fill=80)
    elif sig=="box_tr": d.rectangle([j(800),j(120),j(1190),j(330)],outline=0,width=3); d.line([j(800),j(200),j(1190),j(200)],fill=0,width=2)
    elif sig=="photo_card": d.rectangle([j(60),j(120),j(1160),j(760)],outline=0,width=4); d.rectangle([j(90),j(250),j(330),j(560)],outline=0,width=3,fill=210)
    elif sig=="card_text": d.rectangle([j(60),j(120),j(1160),j(900)],outline=0,width=4); d.line([j(60),j(220),j(1160),j(220)],fill=0,width=3)
    elif sig=="checkgrid":
        for i in range(8):
            for k in range(3): d.rectangle([j(80+k*380),j(900+i*70),j(110+k*380),j(930+i*70)],outline=0,width=2)
    elif sig=="checkgrid_s":
        for i in range(4):
            for k in range(6): d.rectangle([j(80+k*180),j(1000+i*60),j(100+k*180),j(1020+i*60)],outline=0,width=2)
    elif sig=="band2": d.rectangle([j(40),j(110),j(1200),j(170)],fill=80); d.line([j(620),j(600),j(620),j(1100)],fill=0,width=3)
    elif sig=="stamp": d.ellipse([j(900),j(1300),j(1160),j(1560)],outline=90,width=6)
    elif sig=="dborder": d.rectangle([j(30),j(30),j(1210),j(1720)],outline=0,width=5); d.rectangle([j(50),j(50),j(1190),j(1700)],outline=0,width=2)
    elif sig=="emblem_c": d.ellipse([j(560),j(50),j(680),j(170)],outline=0,width=5)
    elif sig=="frame": d.rectangle([j(30),j(30),j(1210),j(1000)],outline=70,width=10)
    elif sig=="emblem_tl": d.polygon([(j(60),j(60)),(j(160),j(60)),(j(110),j(170))],outline=0,width=5)
    elif sig=="sigline":
        for k in range(3): d.line([j(100+k*400),j(1550),j(380+k*400),j(1550)],fill=0,width=3)

def render_page(bl, cls):
    img=Image.new("L",(W,Hh),255); d=ImageDraw.Draw(img)
    if R.random()<.5: d.rectangle([0,0,W,90],fill=R.choice([235,225,245]))   # random issuer colour band shared by many classes
    draw_sig(d,SIGS[cls]); serif=cls in ("Legal Contract","Property & Collateral","Company Constitution & BR")
    y=240 if SIGS[cls] in ("photo_card","card_text") else 200; ytop_start=y
    for k,v in bl:
        if k=="T": d.text((120,y),str(v),font=F(34,True,serif),fill=0); y+=60
        elif k=="r":
            cells=[str(c) for c in v]; colw=(W-240)//len(cells)
            for i,c in enumerate(cells): d.text((120+i*colw,y),c[:24],font=F(23),fill=0)
            d.line([120,y+34,W-120,y+34],fill=120,width=1); y+=44
        else:
            txt=str(v); lines=[txt[i:i+68] for i in range(0,len(txt),68)]
            for ln in lines: d.text((120,y),ln,font=F(24,False,serif),fill=0); y+=36
            y+=8
        if y>Hh-150: break
    return img

LEVELS=["good","fair","poor","phone","photocopy","faded","illegible"]; LEVEL_W=[.30,.20,.10,.20,.10,.07,.03]
def pick_level(): return R.choices(LEVELS,LEVEL_W)[0]
def clutter(img):
    d=ImageDraw.Draw(img)
    for _ in range(R.randint(0,2)):            # rubber stamps
        cx,cy=R.randint(250,950),R.randint(300,1500); rx=R.randint(110,170); d.ellipse([cx-rx,cy-rx//2,cx+rx,cy+rx//2],outline=95,width=5)
        d.text((cx-rx+30,cy-12),R.choice(["VERIFIED","RECEIVED","ORIGINAL SEEN","BRANCH COPY"]),font=F(26,True),fill=95)
    for _ in range(R.randint(2,6)):            # handwriting-like strokes over the text
        x0,y0=R.randint(100,700),R.randint(250,1400); pts=[(x0+i*R.randint(8,16),y0+R.randint(-14,14)) for i in range(R.randint(8,22))]; d.line(pts,fill=70,width=R.randint(2,4))
    if R.random()<.5:                           # signature squiggle
        x0,y0=R.randint(150,800),R.randint(1450,1650); d.line([(x0+i*9,y0+R.randint(-25,25)) for i in range(25)],fill=60,width=3)
    if R.random()<.15:
        for y in (R.randint(300,600),R.randint(1100,1400)): d.ellipse([40,y,80,y+40],fill=40)   # punch holes
    return img
def degrade(img, level):
    nz=np.random.default_rng(R.randint(0,10**9))
    if level in ("good","fair","poor"):
        img=img.rotate(R.uniform(-1.2,1.2) if level!="poor" else R.uniform(-3,3),expand=False,fillcolor=255,resample=Image.BICUBIC)
        rad,noise,sc={"good":(R.uniform(0.3,0.7),6,1.0),"fair":(R.uniform(0.7,1.1),14,0.85),"poor":(R.uniform(1.1,1.6),26,0.7)}[level]
        if sc<1: img=img.resize((int(W*sc),int(Hh*sc)),Image.BILINEAR).resize((W,Hh),Image.BILINEAR)
        img=img.filter(ImageFilter.GaussianBlur(rad)); a=np.asarray(img).astype(np.float32)+nz.normal(0,noise,(Hh,W))
        a=np.clip(a*(0.92 if level!="good" else 1)+(8 if level=="poor" else 0),0,255)
    elif level=="phone":                        # phone photo: desk background, perspective, uneven light
        pad=int(W*0.05); cv=Image.new("L",(W+2*pad,Hh+2*pad),int(R.uniform(40,120))); cv.paste(img,(pad,pad)); w2,h2=cv.size
        j=lambda m:R.uniform(-.045,.045)*m
        cv=cv.transform((w2,h2),Image.QUAD,(j(w2),j(h2),j(w2),h2+j(h2),w2+j(w2),h2+j(h2),w2+j(w2),j(h2)),resample=Image.BICUBIC)
        cv=cv.rotate(R.uniform(-3.5,3.5),fillcolor=70,resample=Image.BICUBIC).filter(ImageFilter.GaussianBlur(R.uniform(0.8,1.5)))
        a=np.asarray(cv).astype(np.float32); g=np.linspace(R.uniform(.5,.85),1.0,a.shape[1 if R.random()<.5 else 0]); a=a*(g[None,:] if len(g)==a.shape[1] else g[:,None])+nz.normal(0,10,a.shape)
        a=np.clip(a,0,255)
    elif level=="photocopy":
        img=img.rotate(R.uniform(-1.5,1.5),fillcolor=255,resample=Image.BICUBIC).filter(ImageFilter.GaussianBlur(0.9)); a=np.asarray(img).astype(np.float32)
        a=np.clip((a-128)*1.5+140,0,255); a[nz.random(a.shape)<0.004]=0; a[:,:R.randint(8,30)]=25
    elif level=="faded":
        a=np.asarray(img.filter(ImageFilter.GaussianBlur(1.0))).astype(np.float32); a=255-(255-a)*R.uniform(.3,.5)+nz.normal(0,8,a.shape); a=np.clip(a,0,255)
    else:                                       # illegible: too blurry / low-res to read
        img=img.resize((int(W*.3),int(Hh*.3)),Image.BILINEAR).resize((W,Hh),Image.BILINEAR).filter(ImageFilter.GaussianBlur(4.5)); a=np.clip(np.asarray(img).astype(np.float32)+nz.normal(0,25,(Hh,W)),0,255)
    return Image.fromarray(a.astype(np.uint8))

def write_file(path, fmt, cls, bl, level):
    text=blocks_text(bl)
    if fmt in ("jpg","png","tiff","pdf_scan"):
        pg=render_page(bl,cls); pg=clutter(pg) if R.random()<.3 else pg; img=degrade(pg,level)
        if fmt=="jpg": img.save(path,"JPEG",quality={"good":75,"fair":55,"poor":35,"phone":45,"photocopy":50,"faded":55,"illegible":30}[level])
        elif fmt=="png": img.save(path,"PNG")
        elif fmt=="tiff": img.save(path,"TIFF",compression="tiff_lzw")
        else: img.convert("RGB").save(path,"PDF",resolution=150)
    elif fmt=="pdf_text":
        from reportlab.pdfgen import canvas
        c=canvas.Canvas(path); y=800
        for k,v in bl:
            s=" | ".join(map(str,v)) if k=="r" else str(v)
            c.setFont("Helvetica-Bold" if k=="T" else "Helvetica",12 if k=="T" else 9)
            for i in range(0,len(s),110): c.drawString(40,y,s[i:i+110]); y-=14
            if y<60: break
        c.save()
    elif fmt=="docx":
        import docx; dd=docx.Document()
        for k,v in bl:
            if k=="T": dd.add_heading(str(v),1)
            elif k=="r": dd.add_paragraph("\t".join(map(str,v)))
            else: dd.add_paragraph(str(v))
        dd.save(path)
    elif fmt=="xlsx":
        import openpyxl; wb=openpyxl.Workbook(); ws=wb.active
        for k,v in bl: ws.append(list(map(str,v)) if k=="r" else [str(v)])
        wb.save(path)
    elif fmt=="eml":
        m=email.message.EmailMessage(); m["From"]=f"{R.choice(FN).lower()}@mail.com"; m["To"]="docs@bank.in"; m["Subject"]=R.choice(["Documents attached","Fwd: as requested","Please find","Re: application"])
        m.set_content(text); open(path,"wb").write(bytes(m))
    else: open(path,"w").write(text)
    return text


import struct, zipfile, csv as _csv
def _cfb_msg(path, subject, body):
    """Minimal Outlook-style .msg: OLE2/CFB container with MAPI message-class (001A), subject (0037) and body (1000)
    streams in UTF-16LE plus a properties stream. Streams are padded to >=4096 bytes so no mini-stream is needed."""
    SEC=512; END=0xFFFFFFFE; FREE=0xFFFFFFFF
    u=lambda x:x.encode("utf-16le")
    def padu(b,sp=u(" ")):
        n=max(4096,((len(b)+SEC-1)//SEC)*SEC); return b+sp*((n-len(b))//2)
    cls=padu(u("IPM.Note")); subj=padu(u(subject)); bod=padu(u(body))
    entries=struct.pack("<IIII",0x001A001F,6,len(u("IPM.Note"))+2,0)+struct.pack("<IIII",0x0037001F,6,len(u(subject))+2,0)+struct.pack("<IIII",0x1000001F,6,len(u(body))+2,0)
    props=b"\x00"*8+struct.pack("<IIII",0,0,0,0)+b"\x00"*8+entries; props=props+b"\x00"*(max(4096,((len(props)+SEC-1)//SEC)*SEC)-len(props))
    streams=[("__properties_version1.0",props),("__substg1.0_001A001F",cls),("__substg1.0_0037001F",subj),("__substg1.0_1000001F",bod)]
    nsec=[len(b)//SEC for _,b in streams]; start=[]; cur=3
    for n in nsec: start.append(cur); cur+=n
    nfat=(cur+127)//128; fat=[FREE]*(128*nfat); fat[0]=0xFFFFFFFD; fat[1]=2; fat[2]=END
    for st,n in zip(start,nsec):
        for k in range(n): fat[st+k]=st+k+1 if k<n-1 else END
    def ent(name,typ,left,right,child,startsec,size):
        nm=name.encode("utf-16le")+b"\x00\x00"; return nm.ljust(64,b"\x00")+struct.pack("<HBBIII",len(nm),typ,1,left,right,child)+b"\x00"*16+struct.pack("<I",0)+b"\x00"*16+struct.pack("<IQ",startsec,size)
    # entries: 0 root, 1 props, 2 class, 3 subject, 4 body ; name order: class < subject < body < properties
    d=(ent("Root Entry",5,FREE,FREE,3,END,0)+ent(streams[0][0],2,FREE,FREE,FREE,start[0],len(props))+ent(streams[1][0],2,FREE,FREE,FREE,start[1],len(cls))
       +ent(streams[2][0],2,2,4,FREE,start[2],len(subj))+ent(streams[3][0],2,FREE,1,FREE,start[3],len(bod))).ljust(1024,b"\x00")
    hdr=b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"+b"\x00"*16+struct.pack("<HHHHH",0x3E,3,0xFFFE,9,6)+b"\x00"*6+struct.pack("<IIIIIIIII",0,nfat,1,0,4096,END,0,END,0)
    hdr+=struct.pack("<109I",*([0]+[FREE]*108)); assert len(hdr)==512
    with open(path,"wb") as f: f.write(hdr+b"".join(struct.pack("<I",x) for x in fat)[:512]+d+b"".join(b for _,b in streams))
def _rtf_esc(x): return str(x).replace("\\","\\\\").replace("{","\\{").replace("}","\\}")
def write_extra(path, fmt, bl):
    text=blocks_text(bl)
    if fmt=="pptx":
        from pptx import Presentation; from pptx.util import Inches, Pt
        prs=Presentation(); sl=prs.slides.add_slide(prs.slide_layouts[5]); titles=[v for k,v in bl if k=="T"]
        sl.shapes.title.text=str(titles[0]) if titles else ""
        tf=sl.shapes.add_textbox(Inches(.5),Inches(1.6),Inches(9),Inches(5)).text_frame; tf.word_wrap=True; first=True; skip=bool(titles)
        for k,v in bl:
            if k=="T" and skip and v==titles[0]: skip=False; continue
            p=tf.paragraphs[0] if first else tf.add_paragraph(); p.text=" | ".join(map(str,v)) if k=="r" else str(v); p.font.size=Pt(11); first=False
        prs.save(path)
    elif fmt=="msg":
        subj=R.choice(["Documents attached","Fwd: as requested","Please find","Re: application"]); _cfb_msg(path,subj,text)
    elif fmt=="rtf":
        body="".join(("\\b "+_rtf_esc(v)+"\\b0\\par\n") if k=="T" else (_rtf_esc(" | ".join(map(str,v)) if k=="r" else v)+"\\par\n") for k,v in bl)
        open(path,"w").write("{\\rtf1\\ansi\\deff0{\\fonttbl{\\f0 Arial;}}\\f0\\fs20 "+body+"}")
    elif fmt=="csv":
        with open(path,"w",newline="") as f:
            w=_csv.writer(f)
            for k,v in bl: w.writerow(v if k=="r" else [v])
    return text
EXTRA=["pptx","msg","rtf","csv","zip"]
INNER_EXT={"pdf_text":"pdf","docx":"docx","txt":"txt","jpg":"jpg"}
def build_extra(root, split, per_class):
    """PPTX, MSG, RTF, CSV and ZIP files (the brief's remaining format rows). ZIPs wrap one PDF/DOCX/TXT/JPG."""
    os.makedirs(root,exist_ok=True); rows=[]; i=0
    for cls in CLASSES:
        for k in range(per_class):
            fmt=EXTRA[k%5]; shift=R.random()<.5; bl,amb=make_blocks(cls,shift); alt=LAST_ALT; inner=""; level=""
            p=f"{root}/{split}_{i:05d}.{fmt}"; i+=1
            if fmt=="zip":
                inner=["pdf_text","docx","txt","jpg"][(C[cls]+k//5)%4]; level=pick_level() if inner=="jpg" else ""
                tmp=p+".inner."+INNER_EXT[inner]; text=write_file(tmp,inner,cls,bl,level)
                with zipfile.ZipFile(p,"w",zipfile.ZIP_DEFLATED) as z: z.write(tmp,"document."+INNER_EXT[inner])
                os.remove(tmp)
            else: text=write_extra(p,fmt,bl)
            rows.append(dict(path=p,fmt=fmt,ext=fmt,inner=inner,label=C[cls],alt=alt,amb=int(amb),shift=int(shift),unreadable=int(level=="illegible"),level=level,truth_text=text[:600]))
    for rw in rows:
        b=open(rw["path"],"rb").read(); rw["size"]=len(b); rw["sha256"]=hashlib.sha256(b).hexdigest()
    R.shuffle(rows); return rows

def build_split(root, split, per_class, dup_frac=0.10, seed=0, start=0):
    os.makedirs(root,exist_ok=True); rows=[]; i=start
    for cls in CLASSES:
        for _ in range(per_class):
            fmt=pick_fmt(cls); shift=R.random()<.5; bl,amb=make_blocks(cls,shift); level=pick_level()
            ext={"pdf_text":"pdf","pdf_scan":"pdf","jpg":"jpg","png":"png","tiff":"tiff","docx":"docx","xlsx":"xlsx","eml":"eml","txt":"txt"}[fmt]
            p=f"{root}/{split}_{i:05d}.{ext}"; i+=1
            text=write_file(p,fmt,cls,bl,level)
            rows.append(dict(path=p,fmt=fmt,ext=ext,label=C[cls],alt=LAST_ALT,amb=int(amb),shift=int(shift),unreadable=int(level=="illegible" and fmt in ("jpg","png","tiff","pdf_scan")),level=level if fmt in("jpg","png","tiff","pdf_scan") else "",truth_text=text[:600]))
    n_dup=int(len(rows)*dup_frac)
    for src in R.sample(rows,n_dup):         # exact duplicates (same bytes -> same checksum)
        p=f"{root}/{split}_{i:05d}.{src['ext']}"; i+=1; shutil.copyfile(src["path"],p); rows.append({**src,"path":p,"dup_of":src["path"]})
    for rw in rows:
        b=open(rw["path"],"rb").read(); rw["size"]=len(b); rw["sha256"]=hashlib.sha256(b).hexdigest()
    R.shuffle(rows); return rows

def train_texts(n, ocr_noise_frac=0.45):
    """text-only training corpus (cheap): same generators, with simulated OCR noise on a fraction."""
    X=[];y=[]
    for _ in range(n):
        cls=R.choices(CLASSES,PRIOR.tolist())[0]; bl,amb=make_blocks(cls); tx=blocks_text(bl)
        if R.random()<ocr_noise_frac: tx=ocr_like_noise(tx, R.uniform(.02,.12))
        X.append(tx); y.append(C[cls])
    return X,y
CONF={"o":"0","0":"o","l":"1","1":"l","e":"c","i":"l","s":"5","n":"m","a":"o","B":"8","I":"1"}
def ocr_like_noise(tx,p):
    o=[]
    for ch in tx:
        z=R.random()
        if z<p*.35: continue
        if z<p and ch in CONF: o.append(CONF[ch])
        elif z<p*1.15 and ch==" ": continue
        else: o.append(ch)
    return "".join(o)

if __name__=="__main__":
    import sys, time
    out=sys.argv[1]; t0=time.time()
    part=sys.argv[2]; G_seed=sum(ord(c)*(i+7) for i,c in enumerate(part))*104729; R.seed(G_seed); per=int(sys.argv[3]); start=int(sys.argv[4]) if len(sys.argv)>4 else 0
    rows=build_extra(f"{out}/{part.split('_')[0]}",part,per) if part.endswith("_x") else build_split(f"{out}/{part.split('_')[0]}",part,per,start=start); json.dump(rows,open(f"{out}/{part}.json","w")); val=test=rows
    from collections import Counter
    print(part,len(rows),dict(Counter(r["fmt"] for r in rows)),dict(Counter(r["level"] for r in rows if r["level"])))
    print("gen time",round(time.time()-t0,1),"s")
