const express  =  require('express')
const ejs = require('ejs');

app.set('view engine', 'ejs');

const app = express ()

app.get ('/', (req, res) => {
    res.send('Hello World!')
});

app.listen(3000, () => {
    console.log('Server Started in port 3000')
});oka