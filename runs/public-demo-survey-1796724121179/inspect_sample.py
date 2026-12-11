import io,zipfile,urllib.request as u,sys,ast,json,struct
from pathlib import Path
root=Path(__file__).parent
name=sys.argv[1]
url='https://zenodo.org/records/12659939/files/MineRL'+name+'-v0.zip'
client=u.build_opener(u.ProxyHandler({'https':'http://127.0.0.1:9567'}))
def fetch(span):
    with client.open(u.Request(url,headers={'Range':'bytes='+span}),timeout=30) as f:
        assert f.status==206
        return f.read(),int(f.headers['Content-Range'].split('/')[-1])
tail,size=fetch('-1048576')
class Remote(io.RawIOBase):
    pos=0
    start=size-len(tail)
    block=tail
    def tell(self):return self.pos
    def seek(self,n,whence=0):
        self.pos=[0,self.pos,size][whence]+n
        return self.pos
    def seekable(self):return True
    def read(self,n=-1):
        end=size if n<0 else min(size,self.pos+n)
        if not (self.start<=self.pos and end<=self.start+len(self.block)):
            self.start=self.pos
            self.block,_=fetch(f'{self.pos}-{min(size-1,max(end,self.pos+65536)-1)}')
        b=self.block[self.pos-self.start:end-self.start]
        self.pos=end
        return b
with zipfile.ZipFile(Remote()) as z:
    records=[i for i in z.infolist() if i.filename.endswith('/rendered.npz')]
    print(name,len(records),z.namelist()[:4],flush=True)
    sample=records[len(records)//2]
    raw=z.read(sample)
    (root/(name+'.npz')).write_bytes(raw)
    fields={}
    with zipfile.ZipFile(io.BytesIO(raw)) as inner:
        for f in inner.namelist():
            with inner.open(f) as a:
                assert a.read(6)==b'\x93NUMPY'
                version=a.read(2)
                n=int.from_bytes(a.read(2 if version[0]==1 else 4),'little')
                fields[f]=ast.literal_eval(a.read(n).decode('latin1'))
    result=dict(url=url,member=sample.filename,count=len(records),fields=fields)
    (root/(name+'.json')).write_text(json.dumps(result,indent=2))
    print(sample.filename,list(fields)[:55])