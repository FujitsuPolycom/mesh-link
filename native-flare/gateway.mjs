// Local chat front end and transparent API proxy for the isolated rtx5090-host service.
import http from "node:http";
import {spawn} from "node:child_process";
import {readFileSync} from "node:fs";

const port=8079;
const hostname="127.0.0.1";
const tunnel=18079;
const html=readFileSync(new URL("./chat.html",import.meta.url));
let child, timer, shutting=false, connected=false;

function forward() {
  if (shutting) return;
  const ssh=spawn("ssh",["-NT","-oBatchMode=yes","-oConnectTimeout=6",
    "-oExitOnForwardFailure=yes","-oServerAliveInterval=15","-oServerAliveCountMax=2",
    "-L",hostname+":"+tunnel+":"+hostname+":"+tunnel,"rtx5090-host"],
    {windowsHide:true,stdio:["ignore","ignore","inherit"]});
  child=ssh;
  const ready=setTimeout(()=>{if(child===ssh)connected=true},800);
  ssh.on("error",e=>console.error(e.message));
  ssh.on("close",()=>{
    clearTimeout(ready);
    connected=false;
    if(!shutting)timer=setTimeout(forward,3000);
  });
}
function reject(res,status,message){
  if(res.headersSent){res.destroy();return;}
  res.writeHead(status,{"Content-Type":"application/json"});
  res.end(JSON.stringify({error:{message}}));
}
const server=http.createServer((req,res)=>{
  const host=req.headers.host;
  if(![hostname+":"+port,"localhost:"+port].includes(host))return reject(res,403,"Local access only");
  if(req.headers.origin && req.headers.origin!=="http://"+host)return reject(res,403,"Origin not allowed");
  if(req.headers["sec-fetch-site"]==="cross-site")return reject(res,403,"Cross-site request blocked");
  res.setHeader("Cache-Control","no-store");
  res.setHeader("X-Content-Type-Options","nosniff");
  res.setHeader("X-Frame-Options","DENY");
  res.setHeader("X-Mesh-Gateway","rtx5090-host-qwen4-mtp");
  if(req.method==="GET"&&req.url==="/"){
    res.setHeader("Content-Type","text/html; charset=utf-8");
    res.setHeader("Content-Security-Policy","default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'");
    return res.end(html);
  }
  const path=req.url.split("?")[0];
  if(!((req.method==="GET"&&["/health","/metrics","/v1/models"].includes(path))||
       (req.method==="POST"&&["/v1/chat/completions","/v1/completions","/v1/responses"].includes(path)))){
    return reject(res,404,"Unsupported endpoint");
  }
  if(req.method==="POST"&&!req.headers["content-type"]?.toLowerCase().startsWith("application/json"))
    return reject(res,415,"Expected an application/json request");
  if(!connected)return reject(res,503,"Connecting to rtx5090-host");
  const headers={};
  for(const key of ["accept","content-type","content-length","user-agent"]){
    if(req.headers[key])headers[key]=req.headers[key];
  }
  const upstream=http.request({hostname,port:tunnel,path:req.url,method:req.method,headers,agent:false},reply=>{
    for(const key of ["content-type","retry-after","x-request-id"]){
      if(reply.headers[key])res.setHeader(key,reply.headers[key]);
    }
    res.writeHead(reply.statusCode);
    res.flushHeaders();
    reply.on("error",()=>res.destroy());
    reply.pipe(res);
  });
  upstream.setTimeout(300000,()=>upstream.destroy(new Error("upstream timeout")));
  upstream.on("error",()=>reject(res,502,"Flare is unreachable. Check the rtx5090-host worker."));
  res.on("close",()=>{if(!res.writableFinished)upstream.destroy()});
  req.pipe(upstream);
});
function stop(){
  shutting=true;
  clearTimeout(timer);
  child?.kill();
  server.close();
  server.closeAllConnections();
}
process.on("SIGTERM",stop);
process.on("SIGINT",stop);
server.listen(port,hostname,forward);
